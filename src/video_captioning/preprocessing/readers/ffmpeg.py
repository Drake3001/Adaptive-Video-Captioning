"""FFmpeg reader: ffprobe metadata and streaming raw-frame decoding."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import IO, NamedTuple

import numpy as np

from video_captioning.preprocessing.readers.scaling import scaled_dims
from video_captioning.preprocessing.types import PreprocessingError, VideoMetadata, metric


EXIT_TIMEOUT_SEC = 5.0
"""Upper bound for waiting on an ffmpeg process to exit."""


def ensure_ffmpeg() -> tuple[str, str]:
    """Return (ffmpeg, ffprobe) paths or raise if either is missing."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise PreprocessingError("ffmpeg/ffprobe not found on PATH")
    return ffmpeg, ffprobe


def _parse_fps(value: object) -> float:
    """A positive finite rate from an ffprobe ``num/den`` string, else ``0.0``."""
    if not isinstance(value, str) or not value.strip():
        return 0.0
    try:
        return metric(Fraction(value.strip()))
    except (ValueError, ZeroDivisionError, TypeError):
        return 0.0


def _stream_fps(stream: dict) -> float:
    """``avg_frame_rate``, falling back to ``r_frame_rate`` when it is invalid or zero."""
    return _parse_fps(stream.get("avg_frame_rate")) or _parse_fps(stream.get("r_frame_rate"))


def select_video_stream(streams: list[dict]) -> tuple[int, dict] | None:
    """The video stream to read and its absolute index, or ``None``.

    Cover art (``attached_pic``) is skipped. Among the rest, the first stream
    marked ``default`` wins, else the first one in file order. Probing and
    decoding both use this choice, so metadata and frames always describe the
    same stream. (ffmpeg's own automatic choice, the largest picture, is not
    used: it ignores ``default`` and may change with encoder settings.)
    """
    candidates = []
    for position, stream in enumerate(streams):
        disposition = stream.get("disposition") or {}
        if stream.get("codec_type") != "video" or disposition.get("attached_pic") == 1:
            continue
        index = stream.get("index")
        candidates.append((index if isinstance(index, int) else position, stream))
    if not candidates:
        return None
    defaults = [c for c in candidates if (c[1].get("disposition") or {}).get("default") == 1]
    return (defaults or candidates)[0]


class FFmpegReader:
    """Decodes with the ``ffmpeg`` executable; ffmpeg scales frames to ``max_dim``.

    Frames are streamed one at a time from a pipe, so memory use does not grow
    with video length. The stream is chosen by :func:`select_video_stream`.
    """

    def _probe_json(self, video_path: Path) -> dict:
        _, ffprobe = ensure_ffmpeg()
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or "unknown ffprobe error"
            raise PreprocessingError(f"ffprobe failed for {video_path}: {stderr}")

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as error:
            raise PreprocessingError(f"ffprobe returned invalid JSON for {video_path}") from error
        return payload if isinstance(payload, dict) else {}

    def _video_stream(self, video_path: Path, payload: dict | None = None) -> tuple[int, dict]:
        payload = self._probe_json(video_path) if payload is None else payload
        selected = select_video_stream(payload.get("streams") or [])
        if selected is None:
            raise PreprocessingError(f"No video stream found in {video_path}")
        return selected

    def nominal_fps(self, video_path: Path) -> float:
        """``r_frame_rate`` of the selected stream (the base rate of its timestamps),
        ``0.0`` when unknown. Unlike ``avg_frame_rate`` it is not lowered by gaps."""
        _, stream = self._video_stream(video_path)
        return _parse_fps(stream.get("r_frame_rate"))

    def probe(self, video_path: Path) -> VideoMetadata:
        payload = self._probe_json(video_path)
        _, video_stream = self._video_stream(video_path, payload)

        width = int(metric(video_stream.get("width")))
        height = int(metric(video_stream.get("height")))
        fps = _stream_fps(video_stream)
        frame_count = int(metric(video_stream.get("nb_frames")))

        format_info = payload.get("format") or {}
        duration = metric(format_info.get("duration")) or metric(video_stream.get("duration"))

        if frame_count <= 0 and duration > 0 and fps > 0:
            frame_count = int(round(duration * fps))
        if duration <= 0 and frame_count > 0 and fps > 0:
            duration = frame_count / fps

        return VideoMetadata(
            path=str(video_path),
            duration_sec=duration,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
        )

    def iter_frames(
        self,
        video_path: Path,
        *,
        max_dim: int,
        metadata: VideoMetadata | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield downscaled BGR frames in presentation order, one per decoded frame."""
        frames = self.iter_timed_frames(video_path, max_dim=max_dim, metadata=metadata)
        try:
            for frame in frames:
                yield frame.image
        finally:
            frames.close()

    def iter_timed_frames(
        self,
        video_path: Path,
        *,
        max_dim: int,
        metadata: VideoMetadata | None = None,
    ) -> Iterator[TimedFrame]:
        """Yield every decoded frame once with its presentation timestamp.

        ``-fps_mode passthrough`` keeps ffmpeg from duplicating or dropping
        frames to reach a constant output rate (the raw-video output would
        otherwise be constant-rate), so frame ``i`` here is the ``i``-th
        decoded frame of the source. The ``showinfo`` filter, last in the
        chain, logs each frame's PTS on stderr in the same order; those values
        are seconds on the source time axis shifted so the container starts at
        0, or ``None`` for a frame without a PTS. No extra decoding is needed.

        ``-copyts -start_at_zero`` keeps the source timestamps: without it
        ffmpeg "repairs" large timestamp jumps in formats such as MPEG-TS, which
        would erase real gaps between frames.
        """
        ffmpeg, _ = ensure_ffmpeg()
        meta = metadata or self.probe(video_path)
        stream_index, _ = self._video_stream(video_path)
        target_w, target_h = scaled_dims(meta.width, meta.height, max_dim)
        frame_bytes = target_w * target_h * 3

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-copyts",
            "-start_at_zero",
            "-i",
            str(video_path),
            "-map",
            f"0:{stream_index}",
            "-vf",
            f"scale={target_w}:{target_h},showinfo=checksum=0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        # showinfo is parsed as plain text, independently of terminal preferences.
        env = os.environ.copy()
        env.pop("AV_LOG_FORCE_COLOR", None)
        env["AV_LOG_FORCE_NOCOLOR"] = "1"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        if proc.stdout is None or proc.stderr is None:
            _stop(proc, early=True)
            raise PreprocessingError(f"ffmpeg failed to open its pipes for {video_path}")
        log = None
        finished = False
        count = 0
        try:
            log = _ShowinfoLog(proc.stderr)
            while True:
                raw = proc.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break
                pts = log.pts(count)
                image = np.frombuffer(raw, dtype=np.uint8).reshape(target_h, target_w, 3).copy()
                count += 1
                yield TimedFrame(pts, image)
            finished = True
        finally:
            # Runs on normal end, on close() by the consumer and on errors. Nothing
            # is raised here, so an early stop (which makes ffmpeg exit with
            # SIGPIPE/SIGKILL) never replaces the consumer's own exception.
            return_code = _stop(proc, early=not finished)
            if log is not None:
                log.close()
            else:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
        if return_code is None:
            raise PreprocessingError(f"ffmpeg did not exit after decoding {video_path}")
        if return_code != 0:
            raise PreprocessingError(
                f"ffmpeg decode failed for {video_path} (exit {return_code})"
            )
        if log.count != count:
            raise PreprocessingError(
                f"ffmpeg reported {log.count} frame timestamps for {count} frames of {video_path}"
            )


class TimedFrame(NamedTuple):
    pts: float | None
    """Presentation timestamp in seconds on ffmpeg's input time axis; ``None`` if unknown."""
    image: np.ndarray


_PREFIX = r"^\[Parsed_showinfo_\d+ @ [^\]]*\]\s+"
"""Only the filter's own messages; side-data lines that follow may contain any text."""
_TIME_BASE = re.compile(_PREFIX + r"config in time_base:\s*(\d+)/(\d+)")
_FRAME = re.compile(_PREFIX + r"n:\s*\d+\s+pts:\s*(NOPTS|-?\d+)\s")


class _ShowinfoLog:
    """Collects the ``showinfo`` PTS of every frame from ffmpeg's stderr in a thread.

    The thread also keeps the pipe drained, so ffmpeg never blocks on a full
    stderr. The exact integer PTS and the filter time base are used, not the
    rounded ``pts_time`` text. A reconfigured filter (e.g. after a resolution
    change) logs its time base again and restarts ``n``; entries are therefore
    matched by order, not by ``n``.
    """

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._values: list[float | None] = []
        self._done = False
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._read, name="ffmpeg-showinfo", daemon=True)
        self._thread.start()

    @property
    def count(self) -> int:
        with self._changed:
            return len(self._values)

    def _read(self) -> None:
        time_base = Fraction(0)
        try:
            for raw_line in self._stream:
                line = raw_line.decode("utf-8", "replace")
                if "showinfo" not in line:
                    continue
                if match := _TIME_BASE.match(line):
                    num, den = int(match[1]), int(match[2])
                    time_base = Fraction(num, den) if den else Fraction(0)
                elif match := _FRAME.match(line):
                    value = None if match[1] == "NOPTS" or not time_base else float(int(match[1]) * time_base)
                    with self._changed:
                        self._values.append(value)
                        self._changed.notify_all()
        except (OSError, ValueError):
            pass  # the pipe was closed under us; the frame count check reports a shortfall
        finally:
            with self._changed:
                self._done = True
                self._changed.notify_all()

    def pts(self, index: int) -> float | None:
        """PTS of frame ``index``; ffmpeg logs it before writing the frame's bytes."""
        with self._changed:
            if not self._changed.wait_for(
                lambda: len(self._values) > index or self._done, timeout=EXIT_TIMEOUT_SEC
            ) or len(self._values) <= index:
                raise PreprocessingError(f"ffmpeg reported no timestamp for frame {index}")
            return self._values[index]

    def close(self) -> None:
        """Wait (bounded) for the reader thread after ffmpeg has exited, then close the pipe."""
        self._thread.join(timeout=EXIT_TIMEOUT_SEC)
        try:
            self._stream.close()
        except OSError:
            pass


def _stop(proc: subprocess.Popen[bytes], *, early: bool) -> int | None:
    """Close the pipe and reap ffmpeg with bounded waiting; returns the exit code.

    After a complete read ffmpeg is given ``EXIT_TIMEOUT_SEC`` to exit on its own.
    On an early stop (or if it does not exit) it is killed. ``None`` means the
    process could not be reaped in time; it is then left to the OS.
    """
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            # A failed close must neither replace the consumer's exception nor
            # skip reaping; the pipe is gone either way. Treat it as an early stop.
            early = True
    if not early:
        try:
            return proc.wait(timeout=EXIT_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            pass
    proc.kill()
    try:
        return proc.wait(timeout=EXIT_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        return None

"""FFmpeg reader: ffprobe metadata and streaming raw-frame decoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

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


class FFmpegReader:
    """Decodes with the ``ffmpeg`` executable; ffmpeg scales frames to ``max_dim``.

    Frames are streamed one at a time from a pipe, so memory use does not grow
    with video length.
    """

    def probe(self, video_path: Path) -> VideoMetadata:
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

        streams = payload.get("streams") or []
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if video_stream is None:
            raise PreprocessingError(f"No video stream found in {video_path}")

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
        """Yield downscaled BGR frames in decode order."""
        ffmpeg, _ = ensure_ffmpeg()
        meta = metadata or self.probe(video_path)
        target_w, target_h = scaled_dims(meta.width, meta.height, max_dim)
        frame_bytes = target_w * target_h * 3

        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"scale={target_w}:{target_h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if proc.stdout is None:
            _stop(proc, early=True)
            raise PreprocessingError(f"ffmpeg failed to open stdout pipe for {video_path}")

        finished = False
        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break
                yield np.frombuffer(raw, dtype=np.uint8).reshape(target_h, target_w, 3).copy()
            finished = True
        finally:
            # Runs on normal end, on close() by the consumer and on errors. Nothing
            # is raised here, so an early stop (which makes ffmpeg exit with
            # SIGPIPE/SIGKILL) never replaces the consumer's own exception.
            return_code = _stop(proc, early=not finished)
        if return_code is None:
            raise PreprocessingError(f"ffmpeg did not exit after decoding {video_path}")
        if return_code != 0:
            raise PreprocessingError(
                f"ffmpeg decode failed for {video_path} (exit {return_code})"
            )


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

"""Variable frame rate: every decoded frame once, at its presentation time.

Real-FFmpeg tests generate synthetic VFR clips offline with ``setpts`` (skipped
without ffmpeg); the rest use scripted readers and logs.
"""

import io
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from video_captioning.preprocessing import (
    AdaptiveSampler,
    FFmpegReader,
    PreprocessingConfig,
    PreprocessingError,
    VideoMetadata,
)
from video_captioning.preprocessing.readers import ffmpeg as ffmpeg_module
from video_captioning.preprocessing.readers.ffmpeg import TimedFrame, _ShowinfoLog, select_video_stream
from video_captioning.preprocessing.sampling.activity import (
    ActivityScorer,
    ActivityScoringConfig,
    smooth_centered_in_time,
)
from video_captioning.preprocessing.sampling.timing import (
    PresentationClock,
    constant_rate_times,
    presentation_times,
)

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
VFR_TIMES = [0.0, 0.1, 0.2, 2.3, 2.4, 2.5]


def _proportional(max_frames: int, context_frames: int = 0) -> PreprocessingConfig:
    return PreprocessingConfig.model_validate({"sampling": {
        "max_frames": max_frames, "context_frames": context_frames,
        "allocation": {"method": "proportional", "min_interval_seconds": 0.25},
    }})


def _gaussian(max_frames: int | None, context_frames: int = 0) -> PreprocessingConfig:
    return PreprocessingConfig.model_validate(
        {"sampling": {"max_frames": max_frames, "context_frames": context_frames, "seed": 1}}
    )


class CountingReader(FFmpegReader):
    def __init__(self) -> None:
        super().__init__()
        self.passes = 0

    def iter_timed_frames(self, *args, **kwargs):
        self.passes += 1
        return super().iter_timed_frames(*args, **kwargs)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class RealVfrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls._tmp.name) / "vfr.mp4"
        # Frames 0-2 at 0.0/0.1/0.2 s, frames 3-5 at 2.3/2.4/2.5 s (a 2.1 s freeze).
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi",
             "-i", "testsrc2=size=128x96:rate=10:duration=0.6",
             "-vf", "setpts='if(lt(N,3),N,N+20)'", "-fps_mode", "vfr", str(cls.video)],
            check=True,
        )
        cls.reference = list(FFmpegReader().iter_timed_frames(cls.video, max_dim=512))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def assert_true_frames(self, result, reader: CountingReader, passes: int) -> None:
        self.assertEqual(reader.passes, passes)
        self.assertEqual((result.metadata.frame_count, result.metadata.duration_sec), (6, 2.6))
        for frame in result.frames:
            pts, image = self.reference[frame.index]
            self.assertAlmostEqual(frame.timestamp, pts)
            np.testing.assert_array_equal(frame.image, image)
        times = [frame.timestamp for frame in result.frames]
        self.assertEqual(times, sorted(times))
        self.assertLessEqual(max(times), 2.5 + 1e-9)

    def test_reader_decodes_each_frame_once_with_its_presentation_time(self) -> None:
        self.assertEqual(len(self.reference), 6)
        np.testing.assert_allclose([pts for pts, _ in self.reference], VFR_TIMES, atol=1e-9)
        self.assertEqual(len(list(FFmpegReader().iter_frames(self.video, max_dim=64))), 6)

    def test_proportional_in_one_pass_uses_source_time(self) -> None:
        reader = CountingReader()
        result = AdaptiveSampler(reader).sample(self.video, _proportional(30))
        self.assert_true_frames(result, reader, passes=1)
        times = np.array([frame.timestamp for frame in result.frames])
        # 0.25 s apart on the source axis: at most one frame per 0.2 s burst.
        self.assertEqual(len(times), 2)
        self.assertGreaterEqual(float(np.diff(times).min()), 0.25)

    def test_proportional_second_pass_pairs_images_with_their_times(self) -> None:
        reader = CountingReader()
        result = AdaptiveSampler(reader).sample(self.video, _proportional(2))
        self.assert_true_frames(result, reader, passes=2)

    def test_gaussian_in_one_and_two_passes(self) -> None:
        for max_frames, passes in ((None, 1), (6, 1), (2, 2)):
            with self.subTest(max_frames=max_frames):
                reader = CountingReader()
                result = AdaptiveSampler(reader).sample(self.video, _gaussian(max_frames, 1))
                self.assert_true_frames(result, reader, passes=passes)

    def test_stream_starting_late_is_measured_from_its_first_frame(self) -> None:
        video = Path(self._tmp.name) / "late.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi",
             "-i", "testsrc2=size=64x48:rate=10:duration=0.5",
             "-vf", "setpts='PTS+30+if(gte(N,3),15,0)'", "-fps_mode", "vfr", str(video)],
            check=True,
        )
        expected = [0.0, 0.1, 0.2, 1.8, 1.9]
        frames = list(FFmpegReader().iter_timed_frames(video, max_dim=64))
        clock = PresentationClock(10.0)
        self.assertEqual([round(clock.next(f.pts), 6) for f in frames], expected)
        result = AdaptiveSampler().sample(video, _proportional(8))
        self.assertTrue(result.frames)
        for frame in result.frames:
            self.assertAlmostEqual(frame.timestamp, expected[frame.index])

    def test_forced_terminal_color_does_not_affect_pts(self) -> None:
        with patch.dict(os.environ, AV_LOG_FORCE_COLOR="1"):
            frames = list(FFmpegReader().iter_timed_frames(self.video, max_dim=64))
            self.assertEqual(os.environ["AV_LOG_FORCE_COLOR"], "1")
        self.assertEqual([frame.pts for frame in frames], [frame.pts for frame in self.reference])

    def test_early_close_reaps_ffmpeg_and_its_log_thread(self) -> None:
        frames = FFmpegReader().iter_timed_frames(self.video, max_dim=64)
        next(frames)
        frames.close()
        self.assertFalse([t for t in threading.enumerate() if t.name == "ffmpeg-showinfo"])


class PresentationClockTests(unittest.TestCase):
    def test_origin_is_the_first_frame(self) -> None:
        for start in (0.0, 5.0, -0.2):
            clock = PresentationClock(10.0)
            self.assertEqual([round(clock.next(start + t), 9) for t in VFR_TIMES], VFR_TIMES)

    def test_missing_pts_continue_one_period_after_the_previous_frame(self) -> None:
        clock = PresentationClock(10.0)
        times = [clock.next(p) for p in (None, None, 7.2, None, 9.0, float("nan"))]
        np.testing.assert_allclose(times, [0.0, 0.1, 0.2, 0.3, 2.0, 2.1])
        self.assertEqual(clock.missing, 4)

    def test_estimates_cannot_trigger_a_reset(self) -> None:
        clock = PresentationClock(10.0)
        times = [clock.next(p) for p in [0.0] + [None] * 9 + [0.3, 0.4, 1.5]]
        np.testing.assert_allclose(times[-3:], [0.9, 0.9, 1.5])
        self.assertEqual(clock.resets, 0)

    def test_reset_requires_a_strict_jump_between_measured_timestamps(self) -> None:
        for fps, jump in [(10.0, 0.5), (2.0, 1.0)]:
            with self.subTest(fps=fps):
                clock = PresentationClock(fps)
                times = [clock.next(p) for p in (0.0, 1.1, round(1.1 - jump, 1), 1.2)]
                np.testing.assert_allclose(times, [0.0, 1.1, 1.1, 1.2])
                self.assertEqual(clock.resets, 0)
                clock.next(None)
                clock.next(1.2 - jump - 0.001)
                self.assertEqual(clock.resets, 1)

    def test_jitter_does_not_lower_the_reset_reference(self) -> None:
        clock = PresentationClock(10.0)
        times = [clock.next(p) for p in (0, 1, 0.9, 0.45, 0.55, 0.65)]
        np.testing.assert_allclose(times, [0, 1, 1, 1.1, 1.2, 1.3])
        self.assertEqual(clock.resets, 1)

    def test_reset_threshold_uses_source_precision(self) -> None:
        for fps, pts, resets in (
            (10, [0.18, 0.68, 0.18], 0),
            (3, [100000000, 300000002 / 3, 100000000], 0),
            (10, [0, 1, 0.4999999995], 1),
        ):
            with self.subTest(fps=fps):
                clock = PresentationClock(fps)
                for value in pts:
                    clock.next(value)
                self.assertEqual(clock.resets, resets)

    def test_a_clear_jump_back_starts_a_new_segment(self) -> None:
        clock = PresentationClock(10.0)
        # 1.0 s back is a reset; then equal PTS, 0.05 s of jitter and a forward gap.
        times = [clock.next(p) for p in (0.0, 0.5, 1.0, 0.0, 0.1, 0.1, 0.05, 3.0)]
        np.testing.assert_allclose(times, [0.0, 0.5, 1.0, 1.1, 1.2, 1.2, 1.2, 4.1])
        self.assertEqual((clock.resets, clock.reordered), (1, 1))

    def test_times_never_go_backwards(self) -> None:
        clock = PresentationClock(10.0)
        self.assertEqual([clock.next(p) for p in (0.0, 0.5, 0.3, 0.5)], [0.0, 0.5, 0.5, 0.5])
        self.assertEqual(clock.reordered, 1)

    def test_constant_rate_guard(self) -> None:
        nominal = np.arange(300) / 30
        jitter = nominal + np.random.default_rng(1).uniform(-0.016, 0.016, 300)
        np.testing.assert_array_equal(constant_rate_times(jitter, 30.0), nominal)
        np.testing.assert_array_equal(presentation_times(jitter, 30.0), nominal)
        gap = nominal.copy()
        gap[150:] += 0.5
        self.assertIsNone(constant_rate_times(gap, 30.0))
        np.testing.assert_array_equal(presentation_times(gap, 30.0), gap)
        self.assertIsNone(constant_rate_times(VFR_TIMES, 30 / 13))


def _log(*lines: str) -> io.BytesIO:
    return io.BytesIO("".join(f"[Parsed_showinfo_1 @ 0x1] {line}\n" for line in lines).encode())


class ShowinfoLogTests(unittest.TestCase):
    def test_exact_pts_nopts_and_a_reconfigured_time_base(self) -> None:
        log = _ShowinfoLog(_log(
            "config in time_base: 1/90000, frame_rate: 30/1",
            "n:   0 pts:  360000 pts_time:4       duration: 3000",
            "  side data - User Data Unregistered SEI message: n: 9 pts: 1 x",
            "n:   1 pts:NOPTS pts_time:NOPTS",
            "config in time_base: 1/1000, frame_rate: 0/0",
            "n:   0 pts:   12345 pts_time:12.345",
        ))
        self.assertEqual([log.pts(i) for i in range(3)], [4.0, None, 12.345])
        log.close()
        self.assertEqual(log.count, 3)

    def test_missing_entry_is_an_error_not_a_guess(self) -> None:
        log = _ShowinfoLog(_log("config in time_base: 1/10, frame_rate: 10/1", "n: 0 pts: 1"))
        with self.assertRaisesRegex(PreprocessingError, "no timestamp for frame 1"):
            log.pts(1)
        log.close()

    def test_thread_start_failure_reaps_decoder_and_closes_pipes(self) -> None:
        proc = Mock()
        meta = VideoMetadata(path="v", duration_sec=1, fps=10, frame_count=10, width=2, height=2)
        with (
            patch.object(ffmpeg_module, "ensure_ffmpeg", return_value=("ffmpeg", "ffprobe")),
            patch.object(FFmpegReader, "_video_stream", return_value=(0, {})),
            patch.object(ffmpeg_module.subprocess, "Popen", return_value=proc),
            patch.object(threading.Thread, "start", side_effect=RuntimeError("thread unavailable")),
            self.assertRaisesRegex(RuntimeError, "thread unavailable"),
        ):
            list(FFmpegReader().iter_timed_frames(Path("v.mp4"), max_dim=2, metadata=meta))
        proc.kill.assert_called_once()
        proc.wait.assert_called_once()
        proc.stdout.close.assert_called_once()
        proc.stderr.close.assert_called_once()

    def test_reader_rejects_more_timestamps_than_frames(self) -> None:
        proc = Mock()
        proc.stdout.read.side_effect = [b"\x00" * 12, b""]
        proc.stderr = _log("config in time_base: 1/10, frame_rate: 10/1", "n: 0 pts: 0", "n: 1 pts: 1")
        proc.wait.return_value = 0
        meta = VideoMetadata(path="v", duration_sec=1, fps=10.0, frame_count=10, width=2, height=2)
        with (
            patch.object(ffmpeg_module, "ensure_ffmpeg", return_value=("ffmpeg", "ffprobe")),
            patch.object(FFmpegReader, "_video_stream", return_value=(0, {})),
            patch.object(ffmpeg_module.subprocess, "Popen", return_value=proc),
            self.assertRaisesRegex(PreprocessingError, "2 frame timestamps for 1 frames"),
        ):
            list(FFmpegReader().iter_timed_frames(Path("v.mp4"), max_dim=2, metadata=meta))


class ScriptedTimedReader:
    """Frames whose pixel value is the index; pass 2 may report other times."""

    def __init__(self, times: list[float | None], second_pass_times: list[float | None] | None = None):
        self.times = times
        self.second = second_pass_times
        self.passes = 0

    def probe(self, path: Path) -> VideoMetadata:
        return VideoMetadata(path=str(path), duration_sec=0, fps=10.0,
                             frame_count=len(self.times), width=4, height=4)

    def iter_timed_frames(self, path: Path, *, max_dim: int, metadata=None):
        self.passes += 1
        times = self.second if self.passes > 1 and self.second else self.times
        for index, pts in enumerate(times):
            yield TimedFrame(pts, np.full((2, 2, 3), index, dtype=np.uint8))


class SamplerTimingTests(unittest.TestCase):
    def test_second_pass_with_other_times_is_an_error(self) -> None:
        times = [i / 10 for i in range(40)]
        shifted = [t + (1.0 if i >= 5 else 0.0) for i, t in enumerate(times)]
        for config in (_proportional(4), _gaussian(4)):
            with self.subTest(method=config.sampling.allocation.method):
                reader = ScriptedTimedReader(times, shifted)
                with self.assertRaisesRegex(PreprocessingError, "other frame times"):
                    AdaptiveSampler(reader, detector_factory=lambda: _AlwaysImportant()).sample(
                        Path("v.mp4"), config
                    )

    def test_missing_pts_and_no_probe_duration_stay_readable(self) -> None:
        reader = ScriptedTimedReader([None, None, 0.5, 0.6, None])
        result = AdaptiveSampler(reader, detector_factory=lambda: _AlwaysImportant()).sample(
            Path("v.mp4"), _gaussian(None)
        )
        np.testing.assert_allclose([f.timestamp for f in result.frames], [0.0, 0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(result.metadata.duration_sec, 0.5)

    def test_vfr_marks_and_duration_follow_the_measured_times(self) -> None:
        reader = ScriptedTimedReader(VFR_TIMES)
        result = AdaptiveSampler(reader, detector_factory=lambda: _AlwaysImportant()).sample(
            Path("v.mp4"), _gaussian(None)
        )
        self.assertEqual([f.timestamp for f in result.frames], VFR_TIMES)
        self.assertAlmostEqual(result.metadata.duration_sec, 2.6)
        self.assertEqual(reader.passes, 1)


class _AlwaysImportant:
    def process_frame(self, image) -> tuple[bool, float]:
        return True, 1.0


def _frames(count: int, cut_at: int) -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    first, second = (rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(2))
    return [first if i < cut_at else second for i in range(count)]


class ScorerTimingTests(unittest.TestCase):
    def test_constant_rate_jitter_scores_exactly_as_without_times(self) -> None:
        frames = _frames(60, 30)
        plain, timed = ActivityScorer(30.0), ActivityScorer(30.0)
        jitter = np.random.default_rng(2).uniform(-0.01, 0.01, 60)
        for index, frame in enumerate(frames):
            plain.update(frame)
            timed.update(frame, index / 30 + jitter[index])
        a, b = plain.finish(), timed.finish()
        np.testing.assert_array_equal(a.activity, b.activity)
        np.testing.assert_array_equal(a.timestamps, b.timestamps)

    def test_change_after_a_freeze_scores_like_a_cut_at_its_real_time(self) -> None:
        frames = _frames(8, 4)
        times = [0.0, 0.1, 0.2, 0.3, 2.3, 2.4, 2.5, 2.6]
        scorer = ActivityScorer(10.0)
        for frame, t in zip(frames, times):
            scorer.update(frame, t)
        timeline = scorer.finish()
        np.testing.assert_allclose(timeline.timestamps, times)
        self.assertEqual(int(np.argmax(timeline.activity)), 4)
        self.assertGreater(timeline.motion[4], 10 * max(timeline.motion[1:4].max(), 1e-9))
        self.assertTrue(np.all(timeline.activity[:4] == 0))

    def test_zero_gap_leaves_the_averages_unchanged(self) -> None:
        frames = _frames(3, 2)
        scorer = ActivityScorer(10.0)
        for frame, t in zip(frames, (0.0, 0.1, 0.1)):
            scorer.update(frame, t)
        motion = scorer.finish().motion
        self.assertGreater(motion[1], 0.0)
        self.assertEqual(motion[2], motion[1])

    def test_time_smoothing_does_not_cross_a_gap(self) -> None:
        values = np.array([0.0, 0.0, 1.0, 1.0])
        times = np.array([0.0, 0.1, 2.0, 2.1])
        np.testing.assert_allclose(smooth_centered_in_time(values, times, 0.1), [0, 0, 1, 1])
        np.testing.assert_allclose(smooth_centered_in_time(values, times, 0.0), values)
        default = ActivityScoringConfig()
        self.assertGreater(default.smoothing_seconds, 0)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class RealGapAndStreamTests(unittest.TestCase):
    """Gaps a demuxer would "repair", gaps that shrink the average rate, stream choice."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls._tmp.name)
        x264 = ("-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0")
        # 6 frames, a 20 s jump, 6 frames; MPEG-TS flags timestamp discontinuities.
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=128x96:rate=10:duration=1.2",
                "-vf", "setpts=PTS+200*floor(N/6)", *x264, str(d / "gap.ts"))
        # Black at 0.0/0.1/0.2 s, white from 100.3 s: average rate 0.06 FPS.
        _ffmpeg("-f", "lavfi", "-i", "color=black:size=128x96:rate=10:duration=0.6",
                "-vf", "negate=enable='gte(n,3)',setpts='PTS+1000*gte(N,3)'", *x264,
                str(d / "freeze.mp4"))
        # The change comes right after the first frame, before any regular gap.
        _ffmpeg("-f", "lavfi", "-i", "color=black:size=128x96:rate=10:duration=0.5",
                "-vf", "negate=enable='gte(n,1)',setpts='PTS+1000*gte(N,1)'", *x264,
                str(d / "early.mp4"))
        red = ("-f", "lavfi", "-i", "color=red:size=32x24:rate=10:duration=0.5")
        blue = ("-f", "lavfi", "-i", "color=blue:size=128x96:rate=10:duration=0.5")
        _ffmpeg(*red, *blue, "-map", "0", "-map", "1", "-c:v", "libx264",
                "-disposition:v:0", "0", "-disposition:v:1", "default", str(d / "default.mkv"))
        _ffmpeg(*red, *blue, "-map", "0", "-map", "1", "-c:v", "libx264",
                "-disposition:v:0", "0", "-disposition:v:1", "0", str(d / "nodefault.mkv"))
        _ffmpeg("-f", "lavfi", "-i", "color=green:size=64x48", "-frames:v", "1", str(d / "cover.png"))
        _ffmpeg("-i", str(d / "cover.png"), *blue, "-map", "0", "-map", "1", "-c:v:0", "png",
                "-c:v:1", "libx264", "-disposition:v:0", "attached_pic", "-disposition:v:1", "0",
                str(d / "cover.mp4"))
        # Constant 800 FPS stored with millisecond timestamps (1, 2, 1, 2 ms apart).
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=64x48:rate=800:duration=0.5",
                "-c:v", "ffv1", str(d / "q800.mkv"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _times(self, name: str) -> list[float]:
        reader = FFmpegReader()
        clock = PresentationClock(reader.probe(self.dir / name).fps)
        return [round(clock.next(f.pts), 6) for f in reader.iter_timed_frames(self.dir / name, max_dim=64)]

    def test_timestamp_jumps_are_kept_and_start_at_zero(self) -> None:
        self.assertEqual(self._times("gap.ts"), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                                                 20.6, 20.7, 20.8, 20.9, 21.0, 21.1])
        self.assertEqual(self._times("freeze.mp4"), [0.0, 0.1, 0.2, 100.3, 100.4, 100.5])

    def test_gap_clip_in_one_and_two_passes(self) -> None:
        video = self.dir / "gap.ts"
        reference = list(FFmpegReader().iter_timed_frames(video, max_dim=512))
        times = self._times("gap.ts")
        for config, passes in ((_proportional(30), 1), (_proportional(3), 2),
                               (_gaussian(None, 1), 1), (_gaussian(3, 1), 2)):
            with self.subTest(method=config.sampling.allocation.method, passes=passes):
                reader = CountingReader()
                result = AdaptiveSampler(reader).sample(video, config)
                self.assertEqual(reader.passes, passes)
                self.assertTrue(result.frames)
                for frame in result.frames:
                    self.assertAlmostEqual(frame.timestamp, times[frame.index])
                    np.testing.assert_array_equal(frame.image, reference[frame.index].image)

    def test_change_after_a_long_freeze_scores_like_a_cut(self) -> None:
        for name, cut in (("freeze.mp4", 3), ("early.mp4", 1)):
            with self.subTest(video=name):
                video = self.dir / name
                reader = FFmpegReader()
                self.assertLess(reader.probe(video).fps, 1.0)  # the average rate is useless
                self.assertEqual(reader.nominal_fps(video), 10.0)
                scorers: list[ActivityScorer] = []

                def factory(*args, **kwargs):
                    scorers.append(ActivityScorer(*args, **kwargs))
                    return scorers[-1]

                result = AdaptiveSampler(reader, scorer_factory=factory).sample(
                    video, _proportional(1)
                )
                activity = scorers[0].finish().activity
                self.assertTrue(np.all(activity[:cut] == 0), activity)
                self.assertGreater(activity[cut], 0.5, activity)
                self.assertEqual([f.index for f in result.frames], [cut])

    def test_quantised_constant_rate_scores_as_without_times(self) -> None:
        video = self.dir / "q800.mkv"
        reader = FFmpegReader()
        fps = reader.probe(video).fps
        frames = list(reader.iter_timed_frames(video, max_dim=64))
        clock = PresentationClock(fps)
        plain, timed = ActivityScorer(fps), ActivityScorer(fps, frame_period=1 / reader.nominal_fps(video))
        for frame in frames:
            plain.update(frame.image)
            timed.update(frame.image, clock.next(frame.pts))
        self.assertGreater(len({round(b - a, 6) for a, b in zip(clock.times, clock.times[1:])}), 1)
        np.testing.assert_array_equal(plain.finish().activity, timed.finish().activity)

    def test_probe_and_decode_use_the_same_stream(self) -> None:
        cases = {"default.mkv": ((128, 96), (255, 0, 0)), "nodefault.mkv": ((32, 24), (0, 0, 255)),
                 "cover.mp4": ((128, 96), (255, 0, 0))}
        for name, (size, bgr) in cases.items():
            with self.subTest(video=name):
                reader = FFmpegReader()
                meta = reader.probe(self.dir / name)
                [first, *_] = list(reader.iter_frames(self.dir / name, max_dim=512))
                self.assertEqual((meta.width, meta.height), size)
                self.assertEqual(first.shape[:2], size[::-1])
                np.testing.assert_allclose(first[0, 0], bgr, atol=4)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class RealSegmentTests(unittest.TestCase):
    """A clock that starts again mid-file and a run of long gaps at the start."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls._tmp.name)
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=128x96:rate=10:duration=1.2",
                "-c:v", "libx264", "-bf", "0", str(d / "part.ts"))
        part = (d / "part.ts").read_bytes()
        (d / "joined.ts").write_bytes(part + part)  # the second half starts at PTS 0 again
        # Black at 0 and 100.1 s, white from 200.2 s: two 100 s gaps come first.
        _ffmpeg("-f", "lavfi", "-i", "color=black:size=128x96:rate=10:duration=30",
                "-vf", "negate=enable='gte(n,2)',setpts='PTS+1000*gte(N,1)+1000*gte(N,2)'",
                "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0", str(d / "freeze2.mp4"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_concatenated_segments_continue_the_clock_in_both_passes(self) -> None:
        video = self.dir / "joined.ts"
        expected = [round(i / 10, 6) for i in range(24)]
        reference = list(FFmpegReader().iter_timed_frames(video, max_dim=512))
        for max_frames, passes in ((30, 1), (4, 2)):
            with self.subTest(max_frames=max_frames):
                reader = CountingReader()
                result = AdaptiveSampler(reader).sample(video, _proportional(max_frames))
                self.assertEqual(reader.passes, passes)
                self.assertEqual((result.metadata.frame_count, result.metadata.duration_sec), (24, 2.4))
                for frame in result.frames:
                    self.assertAlmostEqual(frame.timestamp, expected[frame.index])
                    np.testing.assert_array_equal(frame.image, reference[frame.index].image)
                self.assertTrue(any(frame.timestamp >= 1.2 for frame in result.frames))

    def test_a_run_of_long_gaps_at_the_start_does_not_set_the_ema_step(self) -> None:
        scorers: list[ActivityScorer] = []

        def factory(fps, config, *, frame_period):
            scorers.append(ActivityScorer(fps, config, frame_period=frame_period))
            return scorers[-1]

        result = AdaptiveSampler(scorer_factory=factory).sample(self.dir / "freeze2.mp4", _proportional(1))
        activity = scorers[0].finish().activity
        self.assertTrue(np.all(activity[:2] == 0), activity[:4])
        self.assertGreater(activity[2], 0.5, activity[:4])
        self.assertGreaterEqual(result.frames[0].timestamp, 200.2)


class StreamSelectionTests(unittest.TestCase):
    def test_default_wins_cover_art_is_skipped_and_order_breaks_ties(self) -> None:
        def video(index, default=0, attached=0):
            return {"index": index, "codec_type": "video",
                    "disposition": {"default": default, "attached_pic": attached}}

        audio = {"index": 0, "codec_type": "audio", "disposition": {"default": 1}}
        cases = [
            ([audio, video(1), video(2, default=1)], 2),
            ([video(0, default=1, attached=1), video(1), video(2)], 1),
            ([audio, video(1), video(2)], 1),
            ([{"codec_type": "video"}], 0),  # index missing: position
        ]
        for streams, expected in cases:
            with self.subTest(streams=streams):
                self.assertEqual(select_video_stream(streams)[0], expected)
        self.assertIsNone(select_video_stream([audio, video(1, attached=1)]))


if __name__ == "__main__":
    unittest.main()

"""Adaptive sampling keeps a bounded number of images; readers are closed deterministically."""

import io
import random
import shutil
import subprocess
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from video_captioning.preprocessing import (
    AdaptiveSampler,
    FFmpegReader,
    PreprocessingConfig,
    PreprocessingError,
    UniformSampler,
    VideoMetadata,
)
from video_captioning.preprocessing.readers import ffmpeg as ffmpeg_module
from video_captioning.preprocessing.sampling.adaptive import PADDING

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class TrackingReader:
    """Streams ``count`` tiny frames whose pixel value encodes the index; records the
    peak number of yielded images still alive, the passes and their closing."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.refs: list[weakref.ref] = []
        self.peak_alive = 0
        self.passes = 0
        self.closed: list[bool] = []

    def probe(self, path: Path) -> VideoMetadata:
        return VideoMetadata(path=str(path), duration_sec=self.count / 30, fps=30.0,
                             frame_count=self.count, width=4, height=4)

    def iter_frames(self, path: Path, *, max_dim: int, metadata: VideoMetadata | None = None):
        self.passes += 1
        pass_no = len(self.closed)
        self.closed.append(False)
        try:
            for index in range(self.count):
                image = np.full((2, 2, 3), index % 251, dtype=np.uint8)
                self.refs.append(weakref.ref(image))
                if index % 64 == 0:
                    self.refs = [ref for ref in self.refs if ref() is not None]
                alive = sum(ref() is not None for ref in self.refs[-4096:])
                self.peak_alive = max(self.peak_alive, alive)
                yield image
                del image
        finally:
            self.closed[pass_no] = True

    def alive_now(self) -> int:
        return sum(ref() is not None for ref in self.refs)


class ScriptedDetector:
    def __init__(self, flags, scores=None) -> None:
        self.flags = flags
        self.scores = scores
        self.position = 0

    def process_frame(self, image):
        index = self.position
        self.position += 1
        score = self.scores[index] if self.scores else float(index % 97)
        return self.flags(index), score


def _padded(changes, count: int) -> set[int]:
    """Indices kept around each change: ``PADDING`` frames before and after."""
    return {i for c in changes for i in range(c - PADDING, c + PADDING + 1) if 0 <= i < count}


def _config(**sampling) -> PreprocessingConfig:
    return PreprocessingConfig.model_validate({"sampling": sampling})


def _sample(reader, flags, scores=None, **sampling):
    sampler = AdaptiveSampler(reader, detector_factory=lambda: ScriptedDetector(flags, scores))
    return sampler.sample(Path("long.mp4"), _config(**sampling))


class AdaptiveMemoryTests(unittest.TestCase):
    LONG = 18_000
    BOUND = 32 + PADDING + 2  # budget + padding buffer + current frame (+1 slack)

    def assert_bounded(self, reader: TrackingReader, result) -> None:
        self.assertLessEqual(reader.peak_alive, self.BOUND)
        self.assertEqual(len(result.frames), 32)
        indices = [frame.index for frame in result.frames]
        self.assertEqual(indices, sorted(set(indices)))
        # The images really are the frames at the selected indices.
        for frame in result.frames:
            self.assertEqual(int(frame.image[0, 0, 0]), frame.index % 251)
            self.assertAlmostEqual(frame.timestamp, frame.index / 30)

    def test_every_frame_important_keeps_only_the_budget_alive(self) -> None:
        reader = TrackingReader(self.LONG)
        result = _sample(reader, lambda i: True, max_frames=32, context_frames=0, seed=1)
        self.assert_bounded(reader, result)
        self.assertEqual(reader.passes, 2)
        self.assertEqual(reader.closed, [True, True])
        del result
        self.assertEqual(reader.alive_now(), 0)

    def test_quiet_long_video_does_not_keep_background_images(self) -> None:
        reader = TrackingReader(self.LONG)
        # Only the first frame changes. With context_frames=0 the ~1,800 unremarkable
        # frames are not background candidates, so they neither hold images nor
        # force a second decoding pass.
        result = _sample(reader, lambda i: i == 0, max_frames=32, context_frames=0, seed=1)
        self.assertLessEqual(reader.peak_alive, self.BOUND)
        self.assertEqual([f.index for f in result.frames], list(range(PADDING + 1)))
        self.assertEqual(reader.passes, 1)
        self.assertEqual(reader.closed, [True])

    def test_without_context_frames_padding_is_kept_in_one_pass(self) -> None:
        reader = TrackingReader(self.LONG)
        change = 9_000
        result = _sample(reader, lambda i: i in (0, change), max_frames=64, context_frames=0, seed=1)
        expected = sorted(_padded([0, change], self.LONG))
        self.assertEqual([f.index for f in result.frames], expected)
        self.assertEqual(reader.passes, 1)
        self.assertLessEqual(reader.peak_alive, 64 + PADDING + 2)
        for frame in result.frames:
            self.assertEqual(int(frame.image[0, 0, 0]), frame.index % 251)

    def test_context_frames_zero_matches_the_previous_selection(self) -> None:
        # Background candidates are never selected with context_frames=0, so not
        # collecting them must not change which frames are chosen.
        scores = [random.Random(9).random() for _ in range(3000)]
        flags = lambda i: i % 40 == 0  # noqa: E731
        with patch(
            "video_captioning.preprocessing.sampling.adaptive.BACKGROUND_PROBABILITY", 0.0
        ):
            reference = _sample(TrackingReader(3000), flags, scores,
                                max_frames=50, context_frames=0, seed=7)
        result = _sample(TrackingReader(3000), flags, scores, max_frames=50, context_frames=0, seed=7)
        self.assertEqual([f.index for f in result.frames], [f.index for f in reference.frames])

    def test_context_frames_come_from_background_within_the_bound(self) -> None:
        reader = TrackingReader(self.LONG)
        result = _sample(reader, lambda i: i % 3000 == 0, max_frames=32, context_frames=4, seed=3)
        self.assert_bounded(reader, result)
        important = _padded(range(0, self.LONG, 3000), self.LONG)
        self.assertEqual(sum(f.index not in important for f in result.frames), 4)

    def test_short_video_is_decoded_once(self) -> None:
        reader = TrackingReader(40)
        result = _sample(reader, lambda i: i == 0, max_frames=32, context_frames=4, seed=2)
        self.assertEqual(reader.passes, 1)
        self.assertEqual(reader.closed, [True])
        self.assertLessEqual(len(result.frames), 32)

    def test_without_a_limit_all_important_frames_are_kept(self) -> None:
        reader = TrackingReader(600)
        result = _sample(reader, lambda i: i % 100 == 0, max_frames=None, context_frames=2, seed=2)
        important = _padded(range(0, 600, 100), 600)
        self.assertEqual(len(result.frames), len(important) + 2)
        self.assertTrue(important <= {frame.index for frame in result.frames})
        self.assertEqual(reader.passes, 1)

    def test_seed_reproduces_the_selection_in_both_paths(self) -> None:
        scores = [random.Random(5).random() for _ in range(self.LONG)]
        for count in (60, self.LONG):  # one pass / two passes
            with self.subTest(count=count):
                runs = [
                    [f.index for f in _sample(
                        TrackingReader(count), lambda i: i % 7 == 0, scores,
                        max_frames=32, context_frames=3, seed=11,
                    ).frames]
                    for _ in range(2)
                ]
                self.assertEqual(runs[0], runs[1])

    def test_no_frame_is_selected_twice(self) -> None:
        # Background candidates just before a change are pulled into its padding.
        for seed in range(30):
            with self.subTest(seed=seed):
                rnd = random.Random(seed)
                flags = [i == 0 or rnd.random() < 0.02 for i in range(400)]
                result = _sample(TrackingReader(400), flags.__getitem__,
                                 max_frames=rnd.choice([None, 10, 40]), context_frames=8, seed=seed)
                indices = [frame.index for frame in result.frames]
                self.assertEqual(len(indices), len(set(indices)))

    def test_detector_failure_closes_the_stream_and_propagates(self) -> None:
        reader = TrackingReader(100)
        detector = Mock()
        detector.process_frame.side_effect = [(True, 0.0)] * 5 + [RuntimeError("detector broke")]
        sampler = AdaptiveSampler(reader, detector_factory=lambda: detector)
        with self.assertRaisesRegex(RuntimeError, "detector broke"):
            sampler.sample(Path("v.mp4"), _config(max_frames=4))
        self.assertEqual(reader.closed, [True])

    def test_second_pass_shorter_than_first_is_an_error(self) -> None:
        reader = TrackingReader(500)
        original = reader.iter_frames

        def shrinking(*args, **kwargs):
            if reader.passes:
                reader.count = 10
            return original(*args, **kwargs)

        reader.iter_frames = shrinking
        with self.assertRaisesRegex(PreprocessingError, "fewer frames"):
            _sample(reader, lambda i: True, max_frames=4, context_frames=0, seed=0)


class UniformClosingTests(unittest.TestCase):
    def test_read_at_is_closed_when_the_consumer_fails(self) -> None:
        closed = []

        def read_at(path, indices, *, max_dim):
            try:
                for index in indices:
                    yield index, np.zeros((2, 2, 3), np.uint8)
            finally:
                closed.append(True)

        reader = Mock()
        reader.probe.return_value = VideoMetadata(
            path="v", duration_sec=10, fps=10.0, frame_count=100, width=2, height=2
        )
        reader.read_at = read_at
        frame_cls = Mock(side_effect=[Mock(), ValueError("consumer failed")])
        with patch("video_captioning.preprocessing.sampling.uniform.Frame", frame_cls):
            with self.assertRaisesRegex(ValueError, "consumer failed"):
                UniformSampler(reader).sample(Path("v.mp4"), _config(method="uniform"))
        self.assertEqual(closed, [True])


class FFmpegShutdownTests(unittest.TestCase):
    def test_stop_kills_after_an_early_close_and_bounds_waiting(self) -> None:
        proc = Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 5)]
        self.assertIsNone(ffmpeg_module._stop(proc, early=True))
        proc.stdout.close.assert_called_once_with()
        proc.kill.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=ffmpeg_module.EXIT_TIMEOUT_SEC)

    def test_stop_waits_then_kills_a_hanging_process_after_a_complete_read(self) -> None:
        proc = Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 5), -9]
        self.assertEqual(ffmpeg_module._stop(proc, early=False), -9)
        proc.kill.assert_called_once_with()

    def test_stop_close_error_still_kills_and_reaps(self) -> None:
        for early in (False, True):
            with self.subTest(early=early):
                proc = Mock()
                proc.stdout.close.side_effect = OSError("broken pipe")
                proc.wait.return_value = -9
                self.assertEqual(ffmpeg_module._stop(proc, early=early), -9)
                proc.kill.assert_called_once_with()
                proc.wait.assert_called_once_with(timeout=ffmpeg_module.EXIT_TIMEOUT_SEC)

    def _failing_close_proc(self, reads) -> Mock:
        proc = Mock()
        proc.stderr = io.BytesIO(
            b"[Parsed_showinfo_1 @ 0x1] config in time_base: 1/10, frame_rate: 10/1\n"
            + b"".join(b"[Parsed_showinfo_1 @ 0x1] n: %d pts: %d pts_time:%d\n" % (n, n, n) for n in range(3))
        )
        proc.stdout.read.side_effect = reads
        proc.stdout.close.side_effect = OSError("close failed")
        proc.wait.return_value = -9
        return proc

    def _frames(self, proc: Mock):
        meta = VideoMetadata(path="v", duration_sec=1, fps=10.0, frame_count=10, width=2, height=2)
        self.enterContext(patch.object(ffmpeg_module, "ensure_ffmpeg", return_value=("ffmpeg", "ffprobe")))
        self.enterContext(patch.object(FFmpegReader, "_video_stream", return_value=(0, {})))
        self.enterContext(patch.object(ffmpeg_module.subprocess, "Popen", return_value=proc))
        return FFmpegReader().iter_frames(Path("v.mp4"), max_dim=2, metadata=meta)

    def test_close_error_does_not_mask_the_original_exception(self) -> None:
        proc = self._failing_close_proc([b"\x00" * 12, ValueError("read failed")])
        frames = self._frames(proc)
        with self.assertRaisesRegex(ValueError, "read failed"):
            list(frames)
        proc.kill.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=ffmpeg_module.EXIT_TIMEOUT_SEC)

    def test_close_error_on_early_stop_is_not_raised(self) -> None:
        proc = self._failing_close_proc([b"\x00" * 12] * 3)
        frames = self._frames(proc)
        next(frames)
        frames.close()  # must not raise OSError
        proc.kill.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=ffmpeg_module.EXIT_TIMEOUT_SEC)

    def test_stop_does_not_kill_a_process_that_exits(self) -> None:
        proc = Mock()
        proc.wait.return_value = 0
        self.assertEqual(ffmpeg_module._stop(proc, early=False), 0)
        proc.kill.assert_not_called()


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class RealFFmpegTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from test_preprocessing_offline import _write_clip

        cls._tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls._tmp.name) / "clip.mp4"
        _write_clip(cls.video)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _capture_processes(self) -> list[subprocess.Popen]:
        processes: list[subprocess.Popen] = []
        real_popen = subprocess.Popen

        def popen(cmd, *args, **kwargs):
            proc = real_popen(cmd, *args, **kwargs)
            if Path(cmd[0]).name == "ffmpeg":  # decoding processes, not ffprobe
                processes.append(proc)
            return proc

        self.enterContext(patch.object(ffmpeg_module.subprocess, "Popen", popen))
        return processes

    def test_early_close_reaps_ffmpeg_without_raising(self) -> None:
        processes = self._capture_processes()
        frames = FFmpegReader().iter_frames(self.video, max_dim=64)
        next(frames)
        frames.close()
        self.assertIsNotNone(processes[0].returncode)

    def test_consumer_error_is_not_masked_by_sigpipe(self) -> None:
        processes = self._capture_processes()
        frames = FFmpegReader().iter_frames(self.video, max_dim=64)
        with self.assertRaisesRegex(ValueError, "consumer"):
            for _ in frames:
                raise ValueError("consumer")
        frames.close()
        self.assertIsNotNone(processes[0].returncode)

    def test_corrupt_file_is_a_preprocessing_error(self) -> None:
        bad = Path(self._tmp.name) / "bad.mp4"
        bad.write_bytes(b"\x00" * 4096)
        meta = VideoMetadata(path=str(bad), duration_sec=1, fps=10.0, frame_count=10, width=32, height=32)
        with self.assertRaises(PreprocessingError):
            list(FFmpegReader().iter_frames(bad, max_dim=32, metadata=meta))

    def test_two_pass_selection_matches_the_decoded_frames(self) -> None:
        processes = self._capture_processes()
        reference = list(FFmpegReader().iter_frames(self.video, max_dim=64))
        config = PreprocessingConfig.model_validate({
            "reading": {"max_dim": 64}, "sampling": {"max_frames": 3, "context_frames": 1, "seed": 4},
        })
        result = AdaptiveSampler().sample(self.video, config)

        self.assertEqual(len(processes), 3)  # reference + two passes
        self.assertTrue(all(proc.returncode is not None for proc in processes))
        self.assertEqual(len(result.frames), 3)
        for frame in result.frames:
            np.testing.assert_array_equal(frame.image, reference[frame.index])


if __name__ == "__main__":
    unittest.main()

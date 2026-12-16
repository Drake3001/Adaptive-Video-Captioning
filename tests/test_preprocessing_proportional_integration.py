"""Proportional sampling wired into preprocessing: configuration, real FFmpeg
decoding of synthetic clips, bounded memory and the YAML -> pipeline path.

Runs offline: clips are generated with ``cv2.VideoWriter`` and the models are
fakes; no API keys, network or real inference.
"""

import asyncio
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from pydantic import ValidationError

from video_captioning.config import PipelineConfig
from video_captioning.preprocessing import (
    AdaptiveSampler,
    FFmpegReader,
    GaussianAllocation,
    PreprocessingConfig,
    ProportionalAllocation,
    VideoProcessor,
)
from video_captioning.preprocessing.sampling.activity import ActivityScorer
from video_captioning.schemas import VideoTask
from video_captioning.pipeline import Pipeline
from tests.test_preprocessing_adaptive_memory import TrackingReader

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
WIDTH, HEIGHT = 160, 120
SPACING = 0.25


def _proportional(**sampling) -> PreprocessingConfig:
    encoding = sampling.pop("encoding", {})
    allocation = {"method": "proportional", **sampling.pop("allocation", {})}
    return PreprocessingConfig.model_validate(
        {"sampling": {**sampling, "allocation": allocation}, "encoding": encoding}
    )


def _write_clip(path: Path, fps: int, seconds: float, *, moving=(), flashes=()) -> None:
    """A static textured background; a large square crosses the frame during
    each ``moving`` interval and the whole frame turns bright during ``flashes``."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise unittest.SkipTest("OpenCV cannot write mp4v files here")
    background = np.full((HEIGHT, WIDTH, 3), 70, dtype=np.uint8)
    background[::8, :] = 90
    background[:, ::8] = 90
    try:
        for index in range(int(round(fps * seconds))):
            t = index / fps
            image = background.copy()
            for start, stop in moving:
                if start <= t < stop:
                    x = int((t - start) / (stop - start) * (WIDTH - 50))
                    image[35:85, x : x + 50] = (30, 200, 240)
            for start, stop in flashes:
                if start <= t < stop:
                    image[:] = 220
            writer.write(image)
    finally:
        writer.release()


class CountingFFmpegReader(FFmpegReader):
    """Counts decoding passes."""

    def __init__(self) -> None:
        super().__init__()
        self.passes = 0

    def iter_timed_frames(self, *args, **kwargs):
        self.passes += 1
        return super().iter_timed_frames(*args, **kwargs)


class ConfigTests(unittest.TestCase):
    def test_gaussian_stays_the_default_without_scoring(self) -> None:
        sampling = PreprocessingConfig().sampling
        self.assertEqual(sampling.method, "adaptive")
        self.assertIsInstance(sampling.allocation, GaussianAllocation)
        self.assertIsNone(sampling.scoring)
        explicit = PreprocessingConfig.model_validate(
            {"sampling": {"allocation": {"method": "gaussian"}, "seed": 3}}
        )
        self.assertEqual(explicit.sampling.allocation, GaussianAllocation())

    def test_proportional_options_and_scoring_are_parsed(self) -> None:
        config = _proportional(
            max_frames=24,
            context_frames=2,
            allocation={"window_seconds": 2.0, "alpha": 1.5, "mean_weight": 0.5,
                        "min_interval_seconds": 0.5},
            scoring={"motion_weight": 1.0, "structure_weight": 0.0},
        )
        allocation = config.sampling.allocation
        self.assertIsInstance(allocation, ProportionalAllocation)
        self.assertEqual(
            (allocation.window_seconds, allocation.alpha, allocation.mean_weight,
             allocation.min_interval_seconds),
            (2.0, 1.5, 0.5, 0.5),
        )
        self.assertEqual(config.sampling.scoring_config.motion_weight, 1.0)
        self.assertEqual(_proportional(max_frames=8).sampling.scoring_config.motion_weight, 0.6)
        # Round trip through a plain mapping keeps the discriminated union.
        self.assertEqual(PreprocessingConfig.model_validate(config.model_dump()), config)

    def test_contradictory_options_are_rejected(self) -> None:
        cases = {
            "scoring with gaussian": {"scoring": {"motion_weight": 1.0}},
            "proportional without a limit": {
                "max_frames": None, "allocation": {"method": "proportional"}},
            "seed with proportional": {"seed": 1, "allocation": {"method": "proportional"}},
            "context above the budget": {
                "max_frames": 4, "context_frames": 5, "allocation": {"method": "proportional"}},
            "proportional with uniform": {
                "method": "uniform", "allocation": {"method": "proportional"}},
            "scoring with uniform": {"method": "uniform", "scoring": {}},
            "proportional key on gaussian": {"allocation": {"method": "gaussian", "alpha": 2}},
            "unknown method": {"allocation": {"method": "peaks"}},
            "missing method": {"allocation": {"alpha": 2}},
        }
        for name, sampling in cases.items():
            with self.subTest(name), self.assertRaises(ValidationError):
                PreprocessingConfig.model_validate({"sampling": sampling})

    def test_parameter_ranges_are_validated(self) -> None:
        bad_allocation = [
            {"window_seconds": 0}, {"alpha": 0}, {"alpha": float("nan")}, {"mean_weight": 1.5},
            {"min_interval_seconds": -0.1}, {"window_seconds": float("inf")}, {"extra": 1},
        ]
        for allocation in bad_allocation:
            with self.subTest(allocation=allocation), self.assertRaises(ValidationError):
                _proportional(allocation=allocation)
        bad_scoring = [
            {"motion_weight": 0, "structure_weight": 0}, {"blur_kernel": 4},
            {"fast_tau_seconds": 1.0, "slow_tau_seconds": 0.5}, {"noise_threshold": 1.0},
            {"raw_weight": -0.1}, {"unknown": True},
        ]
        for scoring in bad_scoring:
            with self.subTest(scoring=scoring), self.assertRaises(ValidationError):
                _proportional(scoring=scoring)

    def test_yaml_example_section_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipeline.yaml"
            path.write_text(
                "preprocessing:\n"
                "  sampling:\n"
                "    method: adaptive\n"
                "    max_frames: 32\n"
                "    context_frames: 4\n"
                "    allocation:\n"
                "      method: proportional\n"
                "      window_seconds: 1.0\n"
                "      alpha: 1.0\n"
                "      mean_weight: 0.7\n"
                "      min_interval_seconds: 0.25\n"
                "    scoring:\n"
                "      motion_weight: 0.6\n"
                "      structure_weight: 0.4\n",
                encoding="utf-8",
            )
            config = PipelineConfig.from_yaml(path)
        self.assertEqual(config.preprocessing.sampling.allocation.method, "proportional")


class ProportionalMemoryTests(unittest.TestCase):
    LONG = 18_000  # 10 minutes at 30 FPS

    def test_long_video_keeps_at_most_the_budget_alive_in_two_passes(self) -> None:
        reader = TrackingReader(self.LONG)
        updates = []

        class RecordingScorer(ActivityScorer):
            def update(self, frame, timestamp=None):
                updates.append(int(frame[0, 0, 0]))
                super().update(frame, timestamp)

        def no_detector():
            raise AssertionError("the change detector must not run for proportional")

        sampler = AdaptiveSampler(
            reader, detector_factory=no_detector, scorer_factory=RecordingScorer
        )
        result = sampler.sample(Path("long.mp4"), _proportional(max_frames=32, context_frames=4))

        # Every frame scored once, in decode order.
        self.assertEqual(updates, [index % 251 for index in range(self.LONG)])
        self.assertLessEqual(reader.peak_alive, 32 + 2)  # budget + current frame (+1 slack)
        self.assertEqual(reader.passes, 2)
        self.assertEqual(reader.closed, [True, True])
        self.assertEqual(len(result.frames), 32)
        indices = [frame.index for frame in result.frames]
        self.assertEqual(indices, sorted(set(indices)))
        for frame in result.frames:
            self.assertEqual(int(frame.image[0, 0, 0]), frame.index % 251)
            self.assertAlmostEqual(frame.timestamp, frame.index / 30)
        times = np.array([frame.timestamp for frame in result.frames])
        self.assertGreaterEqual(float(np.diff(times).min()), SPACING - 1e-9)
        self.assertEqual(result.metadata.frame_count, self.LONG)
        del result, frame
        self.assertEqual(reader.alive_now(), 0)

    def test_video_within_the_budget_is_decoded_once(self) -> None:
        reader = TrackingReader(32)
        result = AdaptiveSampler(reader).sample(Path("short.mp4"), _proportional(max_frames=32))
        self.assertEqual(reader.passes, 1)
        self.assertTrue(result.frames)
        for frame in result.frames:
            self.assertEqual(int(frame.image[0, 0, 0]), frame.index % 251)

    def test_one_frame_over_the_budget_needs_the_second_pass(self) -> None:
        reader = TrackingReader(33)
        AdaptiveSampler(reader).sample(Path("short.mp4"), _proportional(max_frames=32))
        self.assertEqual(reader.passes, 2)
        self.assertLessEqual(reader.peak_alive, 32 + 2)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class RealFFmpegProportionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        env = {"PATH": os.environ.get("PATH", "")}  # preprocessing needs no keys
        self.enterContext(patch.dict(os.environ, env, clear=True))

    def _clip(self, name: str, fps: int, seconds: float, **events) -> Path:
        path = self.dir / f"{name}_{fps}.mp4"
        if not path.exists():
            _write_clip(path, fps, seconds, **events)
        return path

    def assert_contract(self, result, fps: int, budget: int) -> None:
        indices = [frame.index for frame in result.frames]
        self.assertEqual(indices, sorted(set(indices)))
        self.assertLessEqual(len(indices), budget)
        times = np.array([frame.timestamp for frame in result.frames])
        np.testing.assert_allclose(times, np.array(indices) / fps)
        if times.size > 1:
            self.assertGreaterEqual(float(np.diff(times).min()), SPACING - 1e-9)

    def test_frames_follow_known_events_at_24_30_and_60_fps(self) -> None:
        for fps in (24, 30, 60):
            with self.subTest(fps=fps):
                video = self._clip("events", fps, 12, moving=[(2, 4)], flashes=[(8, 8.2)])
                reader = CountingFFmpegReader()
                result = AdaptiveSampler(reader).sample(
                    video, _proportional(max_frames=12, context_frames=0)
                )
                self.assert_contract(result, fps, 12)
                self.assertEqual(len(result.frames), 12)
                self.assertEqual(reader.passes, 2)
                times = [frame.timestamp for frame in result.frames]
                # Nothing from the static stretches; the response fades within ~1 s.
                motion = [t for t in times if 2.0 <= t < 5.2]
                flash = [t for t in times if 8.0 <= t < 9.5]
                self.assertEqual(len(motion) + len(flash), 12, times)
                self.assertGreaterEqual(len(motion), 6, times)
                self.assertGreaterEqual(len(flash), 2, times)

                # Pass 2 returned the very frames the selection names.
                wanted = {frame.index: frame.image for frame in result.frames}
                frames = FFmpegReader().iter_frames(video, max_dim=512)
                try:
                    for index, image in enumerate(frames):
                        if index in wanted:
                            np.testing.assert_array_equal(image, wanted[index])
                finally:
                    frames.close()

    def test_static_clip_is_covered_evenly(self) -> None:
        for fps in (24, 30, 60):
            with self.subTest(fps=fps):
                video = self._clip("static", fps, 10)
                result = AdaptiveSampler().sample(
                    video, _proportional(max_frames=5, context_frames=0)
                )
                self.assert_contract(result, fps, 5)
                times = [frame.timestamp for frame in result.frames]
                np.testing.assert_allclose(times, [1, 3, 5, 7, 9], atol=0.1)
                self.assertTrue(all(frame.score == 0.0 for frame in result.frames))

    def test_short_clips_are_decoded_once_and_keep_the_spacing(self) -> None:
        for fps, seconds in ((24, 0.5), (30, 1.0), (60, 0.25)):
            with self.subTest(fps=fps, seconds=seconds):
                video = self._clip(f"short{seconds}", fps, seconds, moving=[(0, seconds)])
                reader = CountingFFmpegReader()
                result = AdaptiveSampler(reader).sample(
                    video, _proportional(max_frames=64, context_frames=2)
                )
                self.assertEqual(reader.passes, 1)
                self.assert_contract(result, fps, 64)
                # At most what fits at the spacing; the greedy placement may
                # leave one slot of that optimum unused (documented).
                feasible = int(np.floor((round(fps * seconds) - 1) / fps / SPACING + 1e-9)) + 1
                self.assertLessEqual(len(result.frames), feasible)
                self.assertGreaterEqual(len(result.frames), max(1, feasible - 1))

    def test_grid_and_frames_through_the_video_processor(self) -> None:
        video = self._clip("events", 30, 12, moving=[(2, 4)], flashes=[(8, 8.2)])
        sampled = AdaptiveSampler().sample(video, _proportional(max_frames=20, context_frames=4))
        expected = [frame.timestamp for frame in sampled.frames]
        for mode in ("grid", "frames"):
            with self.subTest(upload_mode=mode):
                config = _proportional(
                    max_frames=20, context_frames=4,
                    encoding={"upload_mode": mode, "grid_cols": 3, "grid_rows": 2},
                )
                result = VideoProcessor(config).process(video)
                self.assertEqual(result.frame_timestamps, expected)
                self.assertEqual(result.sampled_count, len(expected))
                self.assertEqual(result.post_pruned_count, len(expected))  # no pruning
                if mode == "grid":
                    self.assertEqual(len(result.grids_b64), -(-len(expected) // 6))
                    self.assertEqual(result.frames_b64, [])
                else:
                    self.assertEqual(len(result.frames_b64), len(expected))
                    self.assertEqual(result.grids_b64, [])

    def test_gaussian_default_is_unchanged_by_the_new_options(self) -> None:
        video = self._clip("events", 30, 12, moving=[(2, 4)], flashes=[(8, 8.2)])
        base = {"max_frames": 12, "context_frames": 2, "seed": 5}
        implicit = AdaptiveSampler().sample(
            video, PreprocessingConfig.model_validate({"sampling": base})
        )
        explicit = AdaptiveSampler().sample(
            video,
            PreprocessingConfig.model_validate(
                {"sampling": {**base, "allocation": {"method": "gaussian"}}}
            ),
        )
        self.assertEqual(
            [f.index for f in implicit.frames], [f.index for f in explicit.frames]
        )


CHRONOLOGICAL = (
    '{"global_scene_setting": "A test card", "global_camera": "Static",'
    ' "events": [{"order": 1, "key_actions": ["square moves"], "camera_changes": "none"}]}'
)


class FakeChat:
    """Stands in for a model client; answers without any network access."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.messages: list = []

    async def chat(self, messages, **_kwargs) -> str:
        self.messages.append(messages)
        return CHRONOLOGICAL if self.model == "fake-vlm" else "A square crosses a test card."

    async def aclose(self) -> None:
        pass


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class YamlToPipelineTests(unittest.TestCase):
    def test_proportional_yaml_runs_the_pipeline_with_fake_models(self) -> None:
        for mode in ("frames", "grid"):
            with self.subTest(upload_mode=mode), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                _write_clip(tmp_path / "v1.mp4", 30, 6, moving=[(1, 3)])
                yaml_path = tmp_path / "pipeline.yaml"
                yaml_path.write_text(
                    "preprocessing:\n"
                    "  sampling:\n"
                    "    max_frames: 8\n"
                    "    context_frames: 1\n"
                    "    allocation:\n"
                    "      method: proportional\n"
                    "      min_interval_seconds: 0.25\n"
                    "    scoring:\n"
                    "      motion_weight: 0.7\n"
                    "      structure_weight: 0.3\n"
                    "  encoding:\n"
                    f"    upload_mode: {mode}\n"
                    "inference:\n"
                    "  analysis: {provider: openrouter, model: fake-vlm}\n"
                    "  captions: {provider: openrouter, model: fake-llm, styles: [formal]}\n"
                    "execution:\n"
                    "  max_preprocess_workers: 1\n",
                    encoding="utf-8",
                )
                config = PipelineConfig.from_yaml(yaml_path)
                clients: dict[str, FakeChat] = {}

                def factory(**kwargs) -> FakeChat:
                    return clients.setdefault(kwargs["model"], FakeChat(kwargs["model"]))

                async def run(config=config, factory=factory, tmp_path=tmp_path):
                    async with Pipeline.from_config(
                        config, videos_dir=tmp_path, download=False, client_factory=factory
                    ) as pipeline:
                        return await pipeline.run(
                            [VideoTask(task_id="v1", video_url="https://example.test/v1.mp4")]
                        )

                results = asyncio.run(run())

                self.assertEqual(results[0].status, "success", results[0])
                self.assertEqual(results[0].captions[0].text, "A square crosses a test card.")
                (messages,) = clients["fake-vlm"].messages
                images = [part for part in messages[1]["content"] if part["type"] == "image_url"]
                if mode == "frames":
                    self.assertTrue(1 <= len(images) <= 8)
                else:
                    self.assertEqual(len(images), 1)  # up to 16 frames fit one 4x4 grid

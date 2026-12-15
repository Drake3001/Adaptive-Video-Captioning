"""VideoProcessor with injected fake readers: sampling, pruning and encoding."""

import base64
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from video_captioning.preprocessing import (
    AdaptiveSampler,
    PreprocessingConfig,
    PreprocessingError,
    UniformSampler,
    VideoMetadata,
    VideoProcessor,
)


def _image(level: int) -> np.ndarray:
    return np.full((8, 16, 3), level, dtype=np.uint8)


class FakeOpenCVReader:
    """Serves ``images`` as a video; records seek targets."""

    def __init__(self, metadata: VideoMetadata, images: list[np.ndarray]) -> None:
        self.metadata = metadata
        self.images = images
        self.seeks: list[list[int]] = []

    def probe(self, path: Path) -> VideoMetadata:
        return self.metadata

    def iter_frames(self, path: Path, *, max_dim: int, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
        for index in range(0, len(self.images), step):
            yield index, self.images[index]

    def read_at(self, path: Path, indices: list[int], *, max_dim: int) -> Iterator[tuple[int, np.ndarray]]:
        self.seeks.append(list(indices))
        for index in indices:
            yield index, self.images[index]


class FakeFFmpegReader:
    def __init__(self, metadata: VideoMetadata, images: list[np.ndarray]) -> None:
        self.metadata = metadata
        self.images = images

    def probe(self, path: Path) -> VideoMetadata:
        return self.metadata

    def iter_frames(self, path: Path, *, max_dim: int, metadata: VideoMetadata | None = None):
        yield from self.images


def _config(**sections: dict) -> PreprocessingConfig:
    return PreprocessingConfig.model_validate(sections)


class PreprocessingStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.video = Path(directory) / "sample.mp4"
        self.video.touch()
        self.metadata = VideoMetadata(
            path=str(self.video), duration_sec=10.0, fps=4.0, frame_count=40, width=16, height=8
        )

    def _assert_image_size(self, image: str, *, width: int, height: int) -> None:
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(image, validate=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (height, width, 3))

    def _adaptive(self, important: set[int], *, count: int = 40, **sections: dict):
        detector = Mock()
        detector.process_frame.side_effect = [(i in important, float(i)) for i in range(count)]
        sampler = AdaptiveSampler(
            FakeFFmpegReader(self.metadata, [_image(i) for i in range(count)]),
            detector_factory=lambda: detector,
        )
        return VideoProcessor(_config(**sections), adaptive_sampler=sampler)

    def test_uniform_seeks_prunes_duplicates_and_encodes_both_upload_modes(self) -> None:
        images = [_image(0)] * 4 + [_image(0)] * 4 + [_image(255)] * 32
        for mode in ("grid", "frames"):
            with self.subTest(mode=mode):
                reader = FakeOpenCVReader(self.metadata, images)
                processor = VideoProcessor(
                    _config(
                        sampling={"method": "uniform", "max_frames": 3},
                        encoding={"upload_mode": mode, "grid_cols": 3, "grid_rows": 1},
                    ),
                    uniform_sampler=UniformSampler(reader),
                )
                result = processor.process(self.video)

                self.assertEqual(reader.seeks, [[0, 4, 8]])  # 4 fps -> 1 fps, capped at 3
                self.assertEqual((result.sampled_count, result.post_pruned_count), (3, 2))
                self.assertEqual(result.frame_timestamps, [0.0, 2.0])
                self.assertEqual(result.upload_mode, mode)
                if mode == "grid":
                    self.assertEqual(result.frames_b64, [])
                    self.assertEqual(result.grids_meta, [{
                        "frame_count": 2, "cols": 3, "rows": 1,
                        "empty_cells": 1, "width_px": 48, "height_px": 8,
                    }])
                    self._assert_image_size(result.grids_b64[0], width=48, height=8)
                else:
                    self.assertEqual(result.grids_b64, [])
                    self.assertEqual(len(result.frames_b64), 2)
                    self._assert_image_size(result.frames_b64[0], width=16, height=8)

    def test_uniform_decodes_sequentially_when_frame_count_is_unknown(self) -> None:
        metadata = self.metadata.model_copy(update={"frame_count": 0})
        reader = FakeOpenCVReader(metadata, [_image(i * 20) for i in range(12)])
        processor = VideoProcessor(
            _config(sampling={"method": "uniform", "max_frames": 2}, pruning={"threshold": 0}),
            uniform_sampler=UniformSampler(reader),
        )
        result = processor.process(self.video)
        self.assertEqual(reader.seeks, [])
        self.assertEqual(result.frame_timestamps, [0.0, 1.0])

    def test_adaptive_grid_uses_padding_and_preserves_chronology(self) -> None:
        processor = self._adaptive(
            {5},
            sampling={"context_frames": 0, "max_frames": 24},
            encoding={"grid_cols": 4, "grid_rows": 2},
        )
        result = processor.process(self.video)
        self.assertEqual(result.frame_timestamps, [i / 4 for i in range(21)])
        self.assertEqual((result.sampled_count, result.post_pruned_count), (21, 21))
        self.assertEqual([meta["frame_count"] for meta in result.grids_meta], [8, 8, 5])
        self.assertEqual(result.frames_b64, [])
        self._assert_image_size(result.grids_b64[-1], width=64, height=16)

    def test_adaptive_frames_support_no_frame_cap(self) -> None:
        processor = self._adaptive(
            {0}, count=20,
            sampling={"context_frames": 0, "max_frames": None},
            encoding={"upload_mode": "frames"},
        )
        result = processor.process(self.video)
        self.assertEqual(result.frame_timestamps, [i / 4 for i in range(16)])
        self.assertEqual(result.metadata.frame_count, 20)
        self.assertEqual(len(result.frames_b64), 16)
        self._assert_image_size(result.frames_b64[-1], width=16, height=8)

    def test_adaptive_selection_respects_the_cap_when_context_exceeds_it(self) -> None:
        processor = self._adaptive(
            {0}, sampling={"context_frames": 4, "max_frames": 2, "seed": 1},
            encoding={"upload_mode": "frames"},
        )
        result = processor.process(self.video)
        self.assertEqual(len(result.frames_b64), 2)
        self.assertEqual(result.frame_timestamps, sorted(result.frame_timestamps))

    def test_adaptive_selection_is_reproducible_with_a_seed(self) -> None:
        def run(seed: int) -> list[float]:
            processor = self._adaptive(
                {3, 20, 35}, sampling={"context_frames": 2, "max_frames": 10, "seed": seed},
            )
            return processor.process(self.video).frame_timestamps

        self.assertEqual(run(7), run(7))
        self.assertEqual(run(0), run(0))  # 0 is a valid seed
        self.assertEqual(len(run(7)), 10)

    def test_both_methods_report_missing_local_file(self) -> None:
        for method in ("uniform", "adaptive"):
            with self.subTest(method=method), self.assertRaisesRegex(
                PreprocessingError, "Video file not found"
            ):
                VideoProcessor(_config(sampling={"method": method})).process(
                    self.video.with_suffix(".missing")
                )

    def test_unexpected_reader_errors_become_preprocessing_errors(self) -> None:
        reader = Mock()
        reader.probe.side_effect = cv2.error("decoder exploded at https://x.test/?sig=1")
        processor = VideoProcessor(
            _config(sampling={"method": "uniform"}), uniform_sampler=UniformSampler(reader)
        )
        with self.assertRaisesRegex(PreprocessingError, r"^error while preprocessing sample\.mp4$"):
            processor.process(self.video)


if __name__ == "__main__":
    unittest.main()

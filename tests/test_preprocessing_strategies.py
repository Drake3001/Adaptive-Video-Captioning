import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_captioning.preprocessing.api import preprocess
from video_captioning.preprocessing.options import PreprocessOptions
from video_captioning.preprocessing.types import Frame, PreprocessingError, VideoMetadata


class PreprocessingStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.video = Path(directory) / "sample.mp4"
        self.video.touch()
        self.metadata = VideoMetadata(path=str(self.video), duration_sec=10.0, fps=4.0, frame_count=40, width=16, height=8)

    @staticmethod
    def _image(level: int) -> np.ndarray:
        return np.full((8, 16, 3), level, dtype=np.uint8)

    def _assert_image_size(self, image: str, *, width: int, height: int) -> None:
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(image, validate=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (height, width, 3))

    def test_naive_prunes_duplicates_and_encodes_both_upload_modes(self) -> None:
        for mode in ("grid", "frames"):
            with self.subTest(mode=mode), patch(
                "video_captioning.preprocessing.strategies.naive.sample_and_downscale",
                return_value=(
                    self.metadata,
                    [Frame(i, float(i), self._image(level)) for i, level in enumerate((0, 0, 255))],
                ),
            ) as sample:
                options = PreprocessOptions(strategy="naive", upload_mode=mode, grid_cols=3, grid_rows=1)
                result = preprocess("naive", self.video, options=options)
                sample.assert_called_once_with(self.video, fps=1.0, max_dim=512, max_frames=240)
                self.assertEqual((result.sampled_count, result.post_pruned_count), (3, 2))
                self.assertEqual(result.frame_timestamps, [0.0, 2.0])
                self.assertEqual(result.upload_mode, mode)
                if mode == "grid":
                    self.assertEqual(result.frames_b64, [])
                    self.assertEqual(len(result.grids_b64), 1)
                    self.assertEqual(result.grids_meta, [{
                        "frame_count": 2, "cols": 3, "rows": 1,
                        "empty_cells": 1, "width_px": 48, "height_px": 8,
                    }])
                    self._assert_image_size(result.grids_b64[0], width=48, height=8)
                else:
                    self.assertEqual(result.grids_b64, [])
                    self.assertEqual(len(result.frames_b64), 2)
                    self._assert_image_size(result.frames_b64[0], width=16, height=8)

    def _stub_smart_decoder(self, important_indices: set[int], *, count: int = 40) -> None:
        module = "video_captioning.preprocessing.strategies.smart"
        self.enterContext(patch(f"{module}.probe_metadata", return_value=self.metadata))
        self.enterContext(patch(
            f"{module}.iter_frames",
            return_value=[self._image(i) for i in range(count)],
        ))
        detector = self.enterContext(patch(f"{module}.DetectorState"))
        detector.return_value.process_frame.side_effect = [
            (i in important_indices, float(i)) for i in range(count)
        ]

    def test_smart_grid_uses_padding_and_preserves_chronology(self) -> None:
        self._stub_smart_decoder({5})
        options = PreprocessOptions(
            strategy="smart", context_frames=0, max_frames=24, grid_cols=4, grid_rows=2
        )
        result = preprocess("grid", self.video, options=options)
        self.assertEqual(result.frame_timestamps, [i / 4 for i in range(21)])
        self.assertEqual(result.sampled_count, 21)
        self.assertEqual(result.post_pruned_count, 21)
        self.assertEqual([meta["frame_count"] for meta in result.grids_meta], [8, 8, 5])
        self.assertEqual(len(result.grids_b64), len(result.grids_meta))
        self.assertEqual(result.frames_b64, [])
        self._assert_image_size(result.grids_b64[-1], width=64, height=16)

    def test_smart_frames_support_no_frame_cap(self) -> None:
        self._stub_smart_decoder({0}, count=20)
        options = PreprocessOptions(
            strategy="smart", upload_mode="frames", context_frames=0, max_frames=None
        )
        result = preprocess("frames", self.video, options=options)
        self.assertEqual(result.frame_timestamps, [i / 4 for i in range(16)])
        self.assertEqual(result.metadata.frame_count, 20)
        self.assertEqual(result.grids_b64, [])
        self.assertEqual(len(result.frames_b64), 16)
        self._assert_image_size(result.frames_b64[-1], width=16, height=8)

    def test_smart_selection_respects_the_cap_when_context_exceeds_it(self) -> None:
        self._stub_smart_decoder({0})
        with patch("video_captioning.preprocessing.strategies.smart.random.random", return_value=0):
            options = PreprocessOptions(
                strategy="smart", upload_mode="frames", context_frames=4, max_frames=2
            )
            result = preprocess("frames", self.video, options=options)
        self.assertEqual(len(result.frames_b64), 2)
        self.assertEqual(result.frame_timestamps, sorted(result.frame_timestamps))

    def test_both_strategies_report_missing_local_file(self) -> None:
        for strategy in ("naive", "smart"):
            with self.subTest(strategy=strategy), self.assertRaisesRegex(
                PreprocessingError, "Video file not found"
            ):
                preprocess("missing", self.video.with_suffix(".missing"), options=PreprocessOptions(
                    strategy=strategy
                ))

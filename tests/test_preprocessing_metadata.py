"""Reader metadata is sanitised; real failures surface as PreprocessingError."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2

from video_captioning.preprocessing.api import preprocess
from video_captioning.preprocessing.options import PreprocessOptions
from video_captioning.preprocessing.strategies import ffmpeg_reader
from video_captioning.preprocessing.strategies.naive import read_metadata
from video_captioning.preprocessing.types import PreprocessingError, metric


class MetricTests(unittest.TestCase):
    def test_unknown_values_become_zero(self) -> None:
        for value in (None, "", "abc", -1, -1e9, float("nan"), float("inf"), float("-inf"), "1e999"):
            with self.subTest(value=value):
                self.assertEqual(metric(value), 0.0)
        self.assertEqual(metric("29.97"), 29.97)
        self.assertEqual(metric(12), 12.0)


class OpenCvMetadataTests(unittest.TestCase):
    @patch("video_captioning.preprocessing.strategies.naive.cv2.VideoCapture")
    def test_negative_and_non_finite_properties_are_sanitised(self, capture: MagicMock) -> None:
        props = {
            cv2.CAP_PROP_FPS: float("nan"),
            cv2.CAP_PROP_FRAME_COUNT: -1.0,
            cv2.CAP_PROP_FRAME_WIDTH: 640.0,
            cv2.CAP_PROP_FRAME_HEIGHT: float("inf"),
        }
        capture.return_value.isOpened.return_value = True
        capture.return_value.get.side_effect = props.__getitem__

        meta = read_metadata(Path("v.mp4"))

        self.assertEqual(
            (meta.fps, meta.frame_count, meta.width, meta.height, meta.duration_sec), (0.0, 0, 640, 0, 0.0)
        )


class FfprobeMetadataTests(unittest.TestCase):
    def _probe(self, stream: dict, fmt: dict):
        payload = {"streams": [{"codec_type": "video", **stream}], "format": fmt}
        proc = SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
        with (
            patch.object(ffmpeg_reader, "ensure_ffmpeg", return_value=("ffmpeg", "ffprobe")),
            patch.object(ffmpeg_reader.subprocess, "run", return_value=proc),
        ):
            return ffmpeg_reader.probe_metadata("v.mp4")

    def test_garbage_fields_fall_back(self) -> None:
        meta = self._probe(
            {"width": "1280", "height": -5, "avg_frame_rate": "25/1", "nb_frames": "N/A", "duration": "nan"},
            {"duration": "-3"},
        )
        self.assertEqual((meta.width, meta.height, meta.fps, meta.frame_count, meta.duration_sec), (1280, 0, 25.0, 0, 0.0))

    def test_frame_count_is_derived_from_duration(self) -> None:
        meta = self._probe({"width": 4, "height": 4, "r_frame_rate": "10/1", "nb_frames": "inf"}, {"duration": "2.5"})
        self.assertEqual((meta.frame_count, meta.duration_sec), (25, 2.5))


class PreprocessErrorTests(unittest.TestCase):
    def test_unexpected_reader_errors_become_preprocessing_errors(self) -> None:
        with patch(
            "video_captioning.preprocessing.api.preprocess_smart",
            side_effect=cv2.error("decoder exploded"),
        ):
            with self.assertRaisesRegex(PreprocessingError, r"error while preprocessing v1\.mp4"):
                preprocess("v1", Path("/tmp/videos/v1.mp4"), options=PreprocessOptions(strategy="smart"))


if __name__ == "__main__":
    unittest.main()

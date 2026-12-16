"""Reader metadata is sanitised; real failures surface as PreprocessingError."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2

from video_captioning.preprocessing import FFmpegReader, OpenCVReader
from video_captioning.preprocessing.readers import ffmpeg as ffmpeg_reader
from video_captioning.preprocessing.types import metric


class MetricTests(unittest.TestCase):
    def test_unknown_values_become_zero(self) -> None:
        for value in (None, "", "abc", -1, -1e9, float("nan"), float("inf"), float("-inf"), "1e999"):
            with self.subTest(value=value):
                self.assertEqual(metric(value), 0.0)
        self.assertEqual(metric("29.97"), 29.97)
        self.assertEqual(metric(12), 12.0)


class OpenCvMetadataTests(unittest.TestCase):
    @patch("video_captioning.preprocessing.readers.opencv.cv2.VideoCapture")
    def test_negative_and_non_finite_properties_are_sanitised(self, capture: MagicMock) -> None:
        props = {
            cv2.CAP_PROP_FPS: float("nan"),
            cv2.CAP_PROP_FRAME_COUNT: -1.0,
            cv2.CAP_PROP_FRAME_WIDTH: 640.0,
            cv2.CAP_PROP_FRAME_HEIGHT: float("inf"),
        }
        capture.return_value.isOpened.return_value = True
        capture.return_value.get.side_effect = props.__getitem__

        meta = OpenCVReader().probe(Path("v.mp4"))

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
            return FFmpegReader().probe(Path("v.mp4"))

    def test_garbage_fields_fall_back(self) -> None:
        meta = self._probe(
            {"width": "1280", "height": -5, "avg_frame_rate": "25/1", "nb_frames": "N/A", "duration": "nan"},
            {"duration": "-3"},
        )
        self.assertEqual((meta.width, meta.height, meta.fps, meta.frame_count, meta.duration_sec), (1280, 0, 25.0, 0, 0.0))

    def test_frame_count_is_derived_from_duration(self) -> None:
        meta = self._probe({"width": 4, "height": 4, "r_frame_rate": "10/1", "nb_frames": "inf"}, {"duration": "2.5"})
        self.assertEqual((meta.frame_count, meta.duration_sec), (25, 2.5))


    def test_avg_frame_rate_wins_and_invalid_values_fall_back_to_r_frame_rate(self) -> None:
        cases = [
            ({"avg_frame_rate": "30/1", "r_frame_rate": "60/1"}, 30.0),
            ({"avg_frame_rate": "0/0", "r_frame_rate": "30/1"}, 30.0),
            ({"avg_frame_rate": "0/1", "r_frame_rate": "25/1"}, 25.0),
            ({"avg_frame_rate": "garbage", "r_frame_rate": "24000/1001"}, 24000 / 1001),
            ({"avg_frame_rate": 30, "r_frame_rate": "12/1"}, 12.0),
            ({"r_frame_rate": "15/1"}, 15.0),
            ({"avg_frame_rate": "0/0", "r_frame_rate": "0/0"}, 0.0),
        ]
        for rates, expected in cases:
            with self.subTest(rates=rates):
                meta = self._probe({"width": 4, "height": 4, **rates}, {})
                self.assertAlmostEqual(meta.fps, expected)


if __name__ == "__main__":
    unittest.main()

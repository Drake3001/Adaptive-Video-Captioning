"""UniformSampler over OpenCVReader with a mocked ``cv2.VideoCapture``."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from video_captioning.preprocessing import OpenCVReader, PreprocessingConfig, PreprocessingError, UniformSampler

VIDEO = Path("videos/test.mp4")


def _config(**sampling: object) -> PreprocessingConfig:
    return PreprocessingConfig.model_validate({"sampling": {"method": "uniform", **sampling}})


@patch("video_captioning.preprocessing.readers.opencv.cv2.VideoCapture")
class UniformSamplerTests(unittest.TestCase):
    @staticmethod
    def _capture(video_capture: MagicMock, *, fps: float, frame_count: int, size=(1080, 1920)) -> MagicMock:
        props = {
            cv2.CAP_PROP_FPS: fps,
            cv2.CAP_PROP_FRAME_COUNT: float(frame_count),
            cv2.CAP_PROP_FRAME_WIDTH: float(size[1]),
            cv2.CAP_PROP_FRAME_HEIGHT: float(size[0]),
        }
        cap = video_capture.return_value
        cap.isOpened.return_value = True
        cap.get.side_effect = props.__getitem__
        return cap

    def test_seek_path_respects_max_frames_and_max_dim(self, video_capture: MagicMock) -> None:
        cap = self._capture(video_capture, fps=30.0, frame_count=1800)
        cap.read.return_value = (True, np.zeros((1080, 1920, 3), dtype=np.uint8))

        sampled = UniformSampler(OpenCVReader()).sample(VIDEO, _config(fps=1.0, max_frames=4))

        self.assertEqual(len(sampled.frames), 4)
        self.assertEqual(
            [c.args for c in cap.set.call_args_list],
            [(cv2.CAP_PROP_POS_FRAMES, i) for i in (0, 30, 60, 90)],
        )
        self.assertEqual([f.timestamp for f in sampled.frames], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(sampled.frames[0].image.shape, (288, 512, 3))
        self.assertEqual(sampled.metadata.frame_count, 1800)

    def test_sequential_path_when_target_fps_matches_native(self, video_capture: MagicMock) -> None:
        cap = self._capture(video_capture, fps=1.0, frame_count=3, size=(480, 640))
        frame = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        cap.read.side_effect = [frame, frame, frame, (False, None)]

        sampled = UniformSampler(OpenCVReader()).sample(VIDEO, _config(fps=1.0, max_frames=None))

        self.assertEqual(len(sampled.frames), 3)
        cap.set.assert_not_called()

    def test_raises_when_no_frames_extracted(self, video_capture: MagicMock) -> None:
        cap = self._capture(video_capture, fps=30.0, frame_count=1800)
        cap.read.return_value = (False, None)

        with self.assertRaisesRegex(PreprocessingError, "No frames could be extracted"):
            UniformSampler(OpenCVReader()).sample(VIDEO, _config())

    def test_unknown_fps_is_an_error(self, video_capture: MagicMock) -> None:
        self._capture(video_capture, fps=float("nan"), frame_count=0)

        with self.assertRaisesRegex(PreprocessingError, "Could not determine fps"):
            UniformSampler(OpenCVReader()).sample(VIDEO, _config())

    def test_unopenable_video_is_an_error(self, video_capture: MagicMock) -> None:
        video_capture.return_value.isOpened.return_value = False

        with self.assertRaisesRegex(PreprocessingError, "Could not open video"):
            UniformSampler(OpenCVReader()).sample(VIDEO, _config())


if __name__ == "__main__":
    unittest.main()

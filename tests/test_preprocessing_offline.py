"""End-to-end preprocessing of a synthetic video with the real OpenCV/FFmpeg readers.

Runs offline, without API keys: the clip is generated with ``cv2.VideoWriter``.
"""

import base64
import os
import shutil
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_captioning.preprocessing import PreprocessingConfig, VideoProcessor

FPS = 10
FRAME_COUNT = 50
WIDTH, HEIGHT = 320, 240
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _write_clip(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise unittest.SkipTest("OpenCV cannot write mp4v files here")
    try:
        for index in range(FRAME_COUNT):
            # Three scenes with hard cuts and a moving square inside each.
            level = (40, 140, 230)[min(index // 20, 2)]
            image = np.full((HEIGHT, WIDTH, 3), level, dtype=np.uint8)
            x = (index * 7) % (WIDTH - 40)
            image[100:140, x : x + 40] = (0, 0, 255)
            writer.write(image)
    finally:
        writer.release()


def _decode(b64: str) -> np.ndarray:
    data = np.frombuffer(base64.b64decode(b64, validate=True), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class OfflinePreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls._tmp.name) / "synthetic.mp4"
        _write_clip(cls.video)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        # No provider keys or model settings: preprocessing must not need them.
        env = {"PATH": os.environ.get("PATH", "")}
        self.enterContext(patch.dict(os.environ, env, clear=True))

    def test_default_config_processes_a_file_standalone(self) -> None:
        if not HAS_FFMPEG:
            self.skipTest("ffmpeg/ffprobe not on PATH")
        result = VideoProcessor(PreprocessingConfig()).process(self.video)
        self.assertEqual(result.upload_mode, "grid")
        self.assertGreater(len(result.grids_b64), 0)

    def test_all_method_and_upload_mode_combinations(self) -> None:
        for method, mode in product(("uniform", "adaptive"), ("grid", "frames")):
            with self.subTest(method=method, mode=mode):
                if method == "adaptive" and not HAS_FFMPEG:
                    self.skipTest("ffmpeg/ffprobe not on PATH")
                config = PreprocessingConfig.model_validate({
                    "reading": {"max_dim": 128},
                    "sampling": {"method": method, "fps": 2.0, "max_frames": 6, "seed": 3},
                    "encoding": {"upload_mode": mode, "grid_cols": 3, "grid_rows": 2},
                })
                result = VideoProcessor(config).process(self.video, task_id="synthetic")

                meta = result.metadata
                self.assertAlmostEqual(meta.fps, FPS, places=3)
                self.assertEqual((meta.width, meta.height), (WIDTH, HEIGHT))
                self.assertEqual(meta.frame_count, FRAME_COUNT)
                self.assertAlmostEqual(meta.duration_sec, FRAME_COUNT / FPS, places=1)

                stamps = result.frame_timestamps
                self.assertTrue(0 < len(stamps) <= 6)
                self.assertEqual(stamps, sorted(stamps))
                self.assertTrue(all(0 <= s < FRAME_COUNT / FPS for s in stamps))
                self.assertLessEqual(result.post_pruned_count, result.sampled_count)
                self.assertLessEqual(result.sampled_count, 6)

                if mode == "grid":
                    self.assertEqual(result.frames_b64, [])
                    self.assertEqual(
                        sum(m["frame_count"] for m in result.grids_meta), len(stamps)
                    )
                    grid = _decode(result.grids_b64[0])
                    self.assertEqual(grid.shape, (2 * 96, 3 * 128, 3))
                else:
                    self.assertEqual(result.grids_b64, [])
                    self.assertEqual(len(result.frames_b64), len(stamps))
                    for b64 in result.frames_b64:
                        self.assertEqual(_decode(b64).shape, (96, 128, 3))

    def test_uniform_timestamps_follow_the_target_rate(self) -> None:
        config = PreprocessingConfig.model_validate({
            "sampling": {"method": "uniform", "fps": 2.0, "max_frames": None},
            "pruning": {"threshold": 0},
        })
        result = VideoProcessor(config).process(self.video)
        self.assertEqual(result.frame_timestamps, [i * 0.5 for i in range(10)])


if __name__ == "__main__":
    unittest.main()

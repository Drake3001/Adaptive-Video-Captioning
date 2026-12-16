"""OpenCV reader: metadata, sequential decoding and frame-index seeking."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from video_captioning.preprocessing.readers.scaling import resize_max_dim
from video_captioning.preprocessing.types import PreprocessingError, VideoMetadata, metric


class OpenCVReader:
    """Decodes with ``cv2.VideoCapture``; frames are downscaled to ``max_dim`` as they are read."""

    def probe(self, video_path: Path) -> VideoMetadata:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise PreprocessingError(f"Could not open video: {video_path}")
        try:
            fps = metric(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(metric(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            width = int(metric(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(metric(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            return VideoMetadata(
                path=str(video_path),
                duration_sec=frame_count / fps if fps > 0 else 0.0,
                fps=fps,
                frame_count=frame_count,
                width=width,
                height=height,
            )
        finally:
            cap.release()

    def iter_frames(
        self, video_path: Path, *, max_dim: int, step: int = 1
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Decode sequentially and yield ``(index, frame)`` for every ``step``-th frame.

        Skipped frames are decoded but not resized. Stops at the first read failure.
        """
        cap = self._open(video_path)
        try:
            index = 0
            while True:
                ok, image = cap.read()
                if not ok or image is None:
                    return
                if index % step == 0:
                    yield index, resize_max_dim(image, max_dim)
                index += 1
        finally:
            cap.release()

    def read_at(
        self, video_path: Path, indices: Iterable[int], *, max_dim: int
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Seek to each frame index and yield ``(index, frame)``; stops at the first failure."""
        cap = self._open(video_path)
        try:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok or image is None:
                    return
                yield index, resize_max_dim(image, max_dim)
        finally:
            cap.release()

    @staticmethod
    def _open(video_path: Path) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise PreprocessingError(f"Could not open video for sampling: {video_path}")
        return cap

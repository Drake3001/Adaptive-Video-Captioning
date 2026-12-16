"""Downscaling shared by the readers: the longest edge is capped at ``max_dim``."""

from __future__ import annotations

import cv2
import numpy as np

from video_captioning.preprocessing.types import PreprocessingError


def scaled_dims(width: int, height: int, max_dim: int) -> tuple[int, int]:
    """Target (width, height) keeping the aspect ratio; never upscales."""
    if width <= 0 or height <= 0:
        raise PreprocessingError("Video has invalid dimensions")
    longest = max(width, height)
    if longest <= max_dim:
        return width, height
    scale = max_dim / float(longest)
    return max(1, int(width * scale)), max(1, int(height * scale))


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    height, width = image.shape[:2]
    if max(height, width) <= max_dim:
        return image
    new_w, new_h = scaled_dims(width, height, max_dim)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

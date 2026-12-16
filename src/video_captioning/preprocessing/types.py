from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from video_captioning.schemas import VideoMetadata

# Imported for annotations only: the config module imports the sampling package.
if TYPE_CHECKING:
    from video_captioning.preprocessing.config import UploadMode

__all__ = [
    "Frame",
    "GridImage",
    "PreprocessedVideo",
    "PreprocessingError",
    "VideoMetadata",
    "metric",
]


class PreprocessingError(Exception):
    """Raised for any unrecoverable failure in the preprocessing stage."""


def metric(value: object) -> float:
    """Reader-reported number, or ``0.0`` when unknown (missing, negative, NaN or infinite).

    OpenCV reports unknown counts as ``-1`` or garbage and ffprobe may omit or
    mangle fields; ``0`` lets the existing fallbacks (e.g. fps from duration) apply.
    """
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


@dataclass
class Frame:
    index: int            # position within the sampled sequence
    timestamp: float      # seconds into the source video
    image: np.ndarray     # BGR ndarray (opencv convention)
    score: float = 0.0    # action intensity score from the detector


@dataclass(frozen=True)
class GridImage:
    b64: str
    frame_count: int
    capacity: int
    empty_cells: int
    cols: int
    rows: int
    width_px: int
    height_px: int


@dataclass
class PreprocessedVideo:
    """Encoded images and selection details, safe to return from a worker process."""

    upload_mode: UploadMode
    metadata: VideoMetadata
    sampled_count: int
    post_pruned_count: int
    frame_timestamps: list[float]
    grids: list[GridImage]
    frames_b64: list[str]

    @property
    def grids_b64(self) -> list[str]:
        return [grid.b64 for grid in self.grids]

    @property
    def grids_meta(self) -> list[dict[str, int]]:
        return [
            {
                "frame_count": grid.frame_count,
                "cols": grid.cols,
                "rows": grid.rows,
                "empty_cells": grid.empty_cells,
                "width_px": grid.width_px,
                "height_px": grid.height_px,
            }
            for grid in self.grids
        ]

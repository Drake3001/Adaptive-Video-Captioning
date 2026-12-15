"""Settings shared by the preprocessing strategies and their callers."""

from dataclasses import dataclass
from typing import Literal

type Strategy = Literal["naive", "smart"]
type UploadMode = Literal["grid", "frames"]

STRATEGIES = ("naive", "smart")
UPLOAD_MODES = ("grid", "frames")

DEFAULT_MAX_FRAMES = 240
DEFAULT_MAX_DIM = 512
DEFAULT_TARGET_FPS = 1.0
DEFAULT_PRUNE_THRESHOLD = 5.0
DEFAULT_GRID_COLS = 4
DEFAULT_GRID_ROWS = 4
DEFAULT_CONTEXT_FRAMES = 4


@dataclass(frozen=True)
class PreprocessOptions:
    strategy: Strategy = "naive"
    upload_mode: UploadMode = "grid"
    context_frames: int = DEFAULT_CONTEXT_FRAMES
    fps: float = DEFAULT_TARGET_FPS
    max_dim: int = DEFAULT_MAX_DIM
    prune_threshold: float = DEFAULT_PRUNE_THRESHOLD
    grid_cols: int = DEFAULT_GRID_COLS
    grid_rows: int = DEFAULT_GRID_ROWS
    max_frames: int | None = DEFAULT_MAX_FRAMES

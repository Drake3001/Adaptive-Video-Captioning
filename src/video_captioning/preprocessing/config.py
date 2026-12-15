"""Preprocessing settings, owned by this package and nested like the YAML section.

``reading``  -> decoding and downscaling (``max_dim``)
``sampling`` -> which frames are kept (``uniform`` fixed rate or ``adaptive`` change-based)
``pruning``  -> near-duplicate removal after uniform sampling
``encoding`` -> JPEG grids or individual frames
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

type SamplingMethod = Literal["uniform", "adaptive"]
type UploadMode = Literal["grid", "frames"]

DEFAULT_MAX_DIM = 512
DEFAULT_MAX_FRAMES = 240
DEFAULT_TARGET_FPS = 1.0
DEFAULT_CONTEXT_FRAMES = 4
DEFAULT_PRUNE_THRESHOLD = 5.0
DEFAULT_GRID_COLS = 4
DEFAULT_GRID_ROWS = 4
DEFAULT_JPEG_QUALITY = 85


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ReadingConfig(_Section):
    """Decoding: frames are downscaled while being read, before sampling."""

    max_dim: int = Field(DEFAULT_MAX_DIM, ge=16, description="longest frame edge in pixels")


class SamplingConfig(_Section):
    """Frame selection.

    ``uniform`` reads with OpenCV at a fixed rate (``fps``); ``adaptive`` streams
    every frame through FFmpeg and keeps frames around visual changes plus up to
    ``context_frames`` random background frames.
    """

    method: SamplingMethod = "adaptive"
    max_frames: int | None = Field(
        DEFAULT_MAX_FRAMES,
        ge=1,
        description="uniform: cap on sampled frames before pruning; adaptive: cap on selected "
        "frames; null disables",
    )
    fps: float = Field(DEFAULT_TARGET_FPS, gt=0, description="uniform only: target sampling rate")
    context_frames: int = Field(
        DEFAULT_CONTEXT_FRAMES, ge=0, description="adaptive only: background context frames"
    )
    seed: Annotated[int, Field(ge=0)] | None = Field(
        None,
        description="adaptive only: fixes the random selection; repeatable within one package "
        "version, not across versions (deduplication changed earlier selections)",
    )


class PruningConfig(_Section):
    """Near-duplicate removal; applied after ``uniform`` sampling only."""

    threshold: float = Field(
        DEFAULT_PRUNE_THRESHOLD, ge=0, description="minimum mean abs-diff to the last kept frame"
    )


class EncodingConfig(_Section):
    upload_mode: UploadMode = "grid"
    grid_cols: int = Field(DEFAULT_GRID_COLS, ge=1)
    grid_rows: int = Field(DEFAULT_GRID_ROWS, ge=1)
    jpeg_quality: int = Field(DEFAULT_JPEG_QUALITY, ge=1, le=100)


class PreprocessingConfig(_Section):
    reading: ReadingConfig = ReadingConfig()
    sampling: SamplingConfig = SamplingConfig()
    pruning: PruningConfig = PruningConfig()
    encoding: EncodingConfig = EncodingConfig()

    @model_validator(mode="before")
    @classmethod
    def _reject_previous_layout(cls, data: Any) -> Any:
        """Point users of the earlier layout at the new keys instead of a bare 'extra' error."""
        if not isinstance(data, dict):
            return data
        hints = []
        if "strategy" in data:
            hints.append("strategy -> sampling.method (naive -> uniform, smart -> adaptive)")
        if isinstance(data.get("encoding"), dict) and "max_dim" in data["encoding"]:
            hints.append("encoding.max_dim -> reading.max_dim")
        if isinstance(data.get("sampling"), dict) and "prune_threshold" in data["sampling"]:
            hints.append("sampling.prune_threshold -> pruning.threshold")
        if hints:
            raise ValueError("moved keys: " + "; ".join(hints))
        return data

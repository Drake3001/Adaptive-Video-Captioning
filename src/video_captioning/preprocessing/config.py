"""Preprocessing settings, owned by this package and nested like the YAML section.

``reading``  -> decoding and downscaling (``max_dim``)
``sampling`` -> which frames are kept (``uniform`` fixed rate or ``adaptive``); for
                ``adaptive``, ``sampling.allocation`` picks ``gaussian`` (change
                detector, default) or ``proportional`` (activity, with
                ``sampling.scoring``)
``pruning``  -> near-duplicate removal after uniform sampling
``encoding`` -> JPEG grids or individual frames
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from video_captioning.preprocessing.sampling.activity import ActivityScoringConfig
from video_captioning.preprocessing.sampling.proportional import ProportionalAllocationConfig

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


class GaussianAllocation(_Section):
    """Change-detector candidates, sampled with Gaussian weights around the
    strongest changes plus random background frames (the default)."""

    method: Literal["gaussian"] = "gaussian"


class ProportionalAllocation(ProportionalAllocationConfig):
    """Frames spread over fixed time windows in proportion to their activity
    (``sampling.scoring``); deterministic, needs a finite ``max_frames``."""

    method: Literal["proportional"]


type AllocationSettings = Annotated[
    GaussianAllocation | ProportionalAllocation, Field(discriminator="method")
]


class SamplingConfig(_Section):
    """Frame selection.

    ``uniform`` reads with OpenCV at a fixed rate (``fps``); ``adaptive`` streams
    every frame through FFmpeg and chooses up to ``max_frames`` frames with the
    ``allocation`` method: ``gaussian`` (default) keeps frames around detected
    changes plus up to ``context_frames`` random background frames;
    ``proportional`` scores the activity of every frame (``scoring``) and spreads
    the frames over time in proportion to it, ``context_frames`` of them into
    the largest gaps.
    """

    method: SamplingMethod = "adaptive"
    max_frames: int | None = Field(
        DEFAULT_MAX_FRAMES,
        ge=1,
        description="uniform: cap on sampled frames before pruning; adaptive: cap on selected "
        "frames; null disables (not with proportional allocation)",
    )
    fps: float = Field(DEFAULT_TARGET_FPS, gt=0, description="uniform only: target sampling rate")
    context_frames: int = Field(
        DEFAULT_CONTEXT_FRAMES,
        ge=0,
        description="adaptive only: background frames (gaussian) or frames in the largest gaps "
        "(proportional)",
    )
    seed: Annotated[int, Field(ge=0)] | None = Field(
        None,
        description="adaptive gaussian only: fixes the random selection; repeatable within one "
        "package version, not across versions (deduplication changed earlier selections)",
    )
    allocation: AllocationSettings = Field(
        default_factory=GaussianAllocation,
        description="adaptive only: how the frames are chosen (gaussian | proportional)",
    )
    scoring: ActivityScoringConfig | None = Field(
        None,
        description="adaptive proportional only: activity scoring; null uses the defaults",
    )

    @model_validator(mode="after")
    def _check_combination(self) -> SamplingConfig:
        """Reject options that the chosen method would silently ignore or cannot honour."""
        proportional = self.allocation.method == "proportional"
        if self.method == "uniform" and (proportional or self.scoring is not None):
            raise ValueError(
                "allocation.method: proportional and scoring apply to method: adaptive only"
            )
        if not proportional and self.scoring is not None:
            raise ValueError("scoring applies to allocation.method: proportional only")
        if proportional:
            if self.max_frames is None:
                raise ValueError("allocation.method: proportional needs a finite max_frames")
            if self.seed is not None:
                raise ValueError(
                    "seed has no effect with allocation.method: proportional (it is deterministic)"
                )
            if self.context_frames > self.max_frames:
                raise ValueError("context_frames must not exceed max_frames for proportional")
        return self

    @property
    def scoring_config(self) -> ActivityScoringConfig:
        """``scoring`` or the defaults."""
        return self.scoring or ActivityScoringConfig()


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

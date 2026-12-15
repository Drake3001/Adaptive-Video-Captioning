"""Typed pipeline configuration loaded from YAML.

The YAML describes only *how* videos are processed (preprocessing, inference,
execution limits). Where tasks come from and where results go are run-time
arguments of the CLI, and secrets come from the environment (see
:class:`video_captioning.models.settings.ModelSettings`). Loading and validating
a config therefore needs neither files besides the YAML nor API keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from video_captioning.models.caption_generation import list_caption_styles
from video_captioning.models.config import DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_SECONDS, SUPPORTED_PROVIDERS
from video_captioning.models.prompts import list_prompt_names
from video_captioning.preprocessing.options import (
    DEFAULT_CONTEXT_FRAMES,
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    DEFAULT_MAX_DIM,
    DEFAULT_MAX_FRAMES,
    DEFAULT_PRUNE_THRESHOLD,
    DEFAULT_TARGET_FPS,
    PreprocessOptions,
)
from video_captioning.workflow.execution import ConcurrencyConfig

CONTAINER_CONFIG_PATH = Path("/config/pipeline.yaml")
DEFAULT_CONFIG_PATH = Path("config/pipeline.yaml")


class ConfigError(ValueError):
    """Raised when a pipeline configuration file is missing or invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# -- preprocessing -------------------------------------------------------------


class SamplingConfig(_Section):
    """Which frames are taken from the video."""

    fps: float = Field(DEFAULT_TARGET_FPS, gt=0, description="naive: target sampling rate")
    max_frames: int | None = Field(
        DEFAULT_MAX_FRAMES,
        ge=1,
        description="naive: cap before pruning; smart: cap on selected frames; null disables",
    )
    context_frames: int = Field(
        DEFAULT_CONTEXT_FRAMES, ge=0, description="smart: background context frames to keep"
    )
    prune_threshold: float = Field(
        DEFAULT_PRUNE_THRESHOLD, ge=0, description="naive: mean abs-diff pruning threshold"
    )


class EncodingConfig(_Section):
    """How selected frames are encoded for the VLM."""

    upload_mode: Literal["grid", "frames"] = "grid"
    max_dim: int = Field(DEFAULT_MAX_DIM, ge=16, description="longest edge of each frame, px")
    grid_cols: int = Field(DEFAULT_GRID_COLS, ge=1)
    grid_rows: int = Field(DEFAULT_GRID_ROWS, ge=1)


class PreprocessingConfig(_Section):
    strategy: Literal["naive", "smart"] = "smart"
    sampling: SamplingConfig = SamplingConfig()
    encoding: EncodingConfig = EncodingConfig()

    def to_options(self) -> PreprocessOptions:
        """Flatten into the options consumed by the preprocessing strategies."""
        return PreprocessOptions(
            strategy=self.strategy,
            upload_mode=self.encoding.upload_mode,
            context_frames=self.sampling.context_frames,
            fps=self.sampling.fps,
            max_dim=self.encoding.max_dim,
            prune_threshold=self.sampling.prune_threshold,
            grid_cols=self.encoding.grid_cols,
            grid_rows=self.encoding.grid_rows,
            max_frames=self.sampling.max_frames,
        )


# -- inference -----------------------------------------------------------------

OptionalName = Annotated[str, StringConstraints(strip_whitespace=True)] | None


class ModelStageConfig(_Section):
    """Model selection for one inference stage; ``None`` falls back to the environment."""

    provider: OptionalName = None
    model: OptionalName = None
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, ge=1)
    timeout_seconds: float | None = Field(None, gt=0)

    @field_validator("provider", "model")
    @classmethod
    def _empty_is_none(cls, value: str | None) -> str | None:
        return value or None

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.lower()
        if value not in SUPPORTED_PROVIDERS:
            raise ValueError(f"must be one of: {', '.join(SUPPORTED_PROVIDERS)}")
        return value

    def stage(self) -> ModelStageConfig:
        """Only the model-selection fields (drops stage-specific extras such as ``prompt``)."""
        return ModelStageConfig.model_validate(
            self.model_dump(include=set(ModelStageConfig.model_fields))
        )


class AnalysisConfig(ModelStageConfig):
    temperature: float | None = Field(0.0, ge=0, le=2)
    max_tokens: int | None = Field(1024, ge=1)
    timeout_seconds: float | None = Field(DEFAULT_TIMEOUT_SECONDS, gt=0)
    prompt: str = "detailed_chronological"

    @field_validator("prompt")
    @classmethod
    def _known_prompt(cls, value: str) -> str:
        value = value.strip()
        available = list_prompt_names()
        if value not in available:
            raise ValueError(f"unknown analysis prompt '{value}'. Available: {', '.join(available)}")
        return value


class StyleOverride(ModelStageConfig):
    """Per-style overrides; only the keys present in YAML replace the captions defaults."""


class CaptionsConfig(ModelStageConfig):
    max_tokens: int | None = Field(DEFAULT_MAX_TOKENS, ge=1)
    timeout_seconds: float | None = Field(DEFAULT_TIMEOUT_SECONDS, gt=0)
    styles: list[str] | dict[str, StyleOverride | None] | None = Field(
        None,
        description="null: all styles; a list of names; or a mapping of name -> overrides",
    )

    @field_validator("styles")
    @classmethod
    def _known_styles(
        cls, value: list[str] | dict[str, StyleOverride | None] | None
    ) -> list[str] | dict[str, StyleOverride | None] | None:
        if value is None:
            return None
        names = [name.strip() for name in value]
        if isinstance(value, dict):
            value = {name.strip(): override for name, override in value.items()}
        else:
            value = names
        if not names or any(not name for name in names):
            raise ValueError("must name at least one style and names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError("style names must be unique")
        available = list_caption_styles()
        unknown = [name for name in names if name not in available]
        if unknown:
            raise ValueError(
                f"unknown caption style(s): {', '.join(unknown)}. Available: {', '.join(available)}"
            )
        return value

    def configured_styles(self) -> list[str] | None:
        return None if self.styles is None else list(self.styles)

    def model_for_style(self, style: str) -> ModelStageConfig:
        base = self.stage()
        if not isinstance(self.styles, dict) or self.styles.get(style) is None:
            return base
        override = self.styles[style]
        return base.model_copy(update=override.model_dump(exclude_unset=True))


class InferenceConfig(_Section):
    analysis: AnalysisConfig = AnalysisConfig()
    captions: CaptionsConfig = CaptionsConfig()


# -- root ----------------------------------------------------------------------


class PipelineConfig(_Section):
    """Complete processing configuration. Contains no paths and no secrets."""

    preprocessing: PreprocessingConfig = PreprocessingConfig()
    inference: InferenceConfig = InferenceConfig()
    execution: ConcurrencyConfig = ConcurrencyConfig()

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_layout(cls, data: Any) -> Any:
        if isinstance(data, dict):
            legacy = sorted({"input", "output", "pipeline", "vlm", "captions"} & set(data))
            if legacy:
                raise ValueError(
                    f"legacy config keys {legacy}: use preprocessing / inference / execution; "
                    "tasks, output and video paths are CLI arguments now"
                )
        return data

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Parse and validate a YAML file (an empty file yields the defaults)."""
        path = Path(path)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigError(f"Cannot read pipeline config {path}: {error}") from error
        except yaml.YAMLError as error:
            raise ConfigError(f"Invalid YAML in {path}: {error}") from error
        return cls.from_mapping({} if raw is None else raw, source=str(path))

    @classmethod
    def from_mapping(cls, data: Any, *, source: str = "<mapping>") -> Self:
        if not isinstance(data, dict):
            raise ConfigError(f"Pipeline config root must be a mapping ({source})")
        try:
            return cls.model_validate(data)
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
                for item in error.errors(include_url=False)
            )
            raise ConfigError(f"Invalid pipeline config ({source}): {details}") from error

    @property
    def preprocess_options(self) -> PreprocessOptions:
        return self.preprocessing.to_options()


def resolve_config_path(path: Path | None, project_root: Path) -> Path:
    """Resolve the pipeline YAML path.

    With no path, a config mounted at ``/config/pipeline.yaml`` takes precedence
    over ``config/pipeline.yaml``. An explicitly given path must exist; it never
    silently falls back to another config.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
        candidates = [CONTAINER_CONFIG_PATH, path, project_root / path]
    else:
        path = Path(path)
        candidates = [path] if path.is_absolute() else [path, project_root / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ConfigError(f"Pipeline config not found: {path}")


def load_pipeline_config(
    path: Path | None = None, *, project_root: Path | None = None
) -> PipelineConfig:
    """Resolve ``path`` (see :func:`resolve_config_path`) and load it."""
    return PipelineConfig.from_yaml(resolve_config_path(path, project_root or Path.cwd()))

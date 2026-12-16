"""Structured VLM analysis contracts, one per analysis prompt family.

The required fields are the ones each prompt asks for as its core content; the rest
default to empty values. Extra keys returned by the model are kept so the caption
stage sees everything the model produced.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Analysis(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class ChronologicalEvent(_Analysis):
    order: int
    key_actions: list[str] = Field(default_factory=list)
    camera_changes: str | None = None


class ChronologicalAnalysis(_Analysis):
    """``detailed_chronological`` and ``detailed_chronological_frames``."""

    global_scene_setting: str
    global_camera: str | None = None
    events: list[ChronologicalEvent]
    grid_artifacts_ignored: bool = True


class ConciseFactualAnalysis(_Analysis):
    """``concise_factual``."""

    setting: str
    subjects: list[str] = Field(default_factory=list)
    key_actions: list[str] = Field(default_factory=list)
    scene_changes: list[str] = Field(default_factory=list)


class StructuredBreakdownAnalysis(_Analysis):
    """``structured_breakdown``."""

    setting_and_environment: str
    subjects_and_objects: list[str] = Field(default_factory=list)
    actions_and_events: list[str] = Field(default_factory=list)
    camera_movement: str = ""
    notable_details: str = ""


class GenericAnalysis(_Analysis):
    """Fallback for custom prompts without a registered schema: any JSON object."""


VideoAnalysis = (
    ChronologicalAnalysis | ConciseFactualAnalysis | StructuredBreakdownAnalysis | GenericAnalysis
)

ANALYSIS_SCHEMAS: dict[str, type[_Analysis]] = {
    "detailed_chronological": ChronologicalAnalysis,
    "detailed_chronological_frames": ChronologicalAnalysis,
    "concise_factual": ConciseFactualAnalysis,
    "structured_breakdown": StructuredBreakdownAnalysis,
}


class AnalysisValidationError(ValueError):
    """Raised when a parsed model response does not match the prompt's schema."""


def validate_analysis(prompt_name: str, data: Any) -> VideoAnalysis:
    """Validate parsed VLM JSON against the schema of the prompt that produced it."""
    schema = ANALYSIS_SCHEMAS.get(prompt_name, GenericAnalysis)
    if not isinstance(data, dict):
        raise AnalysisValidationError(
            f"Analysis for prompt '{prompt_name}' must be a JSON object, got {type(data).__name__}"
        )
    try:
        return schema.model_validate(data)
    except ValidationError as error:
        raise AnalysisValidationError(
            f"Analysis for prompt '{prompt_name}' does not match {schema.__name__}: "
            f"{error.error_count()} error(s): "
            + "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors(include_url=False)
            )
        ) from error

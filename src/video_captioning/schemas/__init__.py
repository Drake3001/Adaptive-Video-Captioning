"""Validated data contracts shared across the package (depends only on pydantic)."""

from video_captioning.schemas.analysis import (
    ANALYSIS_SCHEMAS,
    AnalysisValidationError,
    ChronologicalAnalysis,
    ChronologicalEvent,
    ConciseFactualAnalysis,
    GenericAnalysis,
    StructuredBreakdownAnalysis,
    VideoAnalysis,
    validate_analysis,
)
from video_captioning.schemas.result import (
    ALL_STYLES_FAILED,
    CaptionResult,
    TaskStatus,
    VideoResult,
    dump_results,
    status_for,
)
from video_captioning.schemas.task import (
    InvalidTask,
    VideoTask,
    parse_tasks,
    reject_duplicate_ids,
    require_valid_tasks,
)
from video_captioning.schemas.video import VideoMetadata

__all__ = [
    "ALL_STYLES_FAILED",
    "ANALYSIS_SCHEMAS",
    "AnalysisValidationError",
    "CaptionResult",
    "ChronologicalAnalysis",
    "ChronologicalEvent",
    "ConciseFactualAnalysis",
    "GenericAnalysis",
    "InvalidTask",
    "StructuredBreakdownAnalysis",
    "TaskStatus",
    "VideoAnalysis",
    "VideoMetadata",
    "VideoResult",
    "VideoTask",
    "dump_results",
    "parse_tasks",
    "reject_duplicate_ids",
    "require_valid_tasks",
    "status_for",
    "validate_analysis",
]

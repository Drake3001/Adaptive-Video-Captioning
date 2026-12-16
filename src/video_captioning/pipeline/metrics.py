"""Per-task outcomes with stage timings and selection counts for benchmarks.

No images, prompts, raw analyses or SDK details are kept here.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from video_captioning.schemas import VideoMetadata, VideoResult

Stage = Literal["input", "fetch", "preprocess", "analysis", "captions"]
"""Where a task stopped: an invalid record, a pipeline stage, or all of its styles."""


class PreprocessMetrics(BaseModel):
    """Fetch and preprocessing timings plus what preprocessing selected."""

    model_config = ConfigDict(frozen=True)

    fetch_s: float = Field(ge=0)
    preprocess_s: float = Field(ge=0)
    total_s: float = Field(ge=0, description="From the start of the fetch to the end of the last stage")
    video: VideoMetadata = Field(
        description="Metadata of the video as read; with VideoStore its path is the private "
        "read snapshot, removed once the task's preprocessing has ended"
    )
    upload_mode: str
    sampled_count: int = Field(ge=0)
    post_pruned_count: int = Field(ge=0)
    image_count: int = Field(ge=0, description="Grid images or individual frames for the VLM")
    frame_timestamps: list[float]


class TaskMetrics(PreprocessMetrics):
    """:class:`PreprocessMetrics` plus the model stages of a captioned task."""

    analysis_s: float = Field(ge=0)
    captions_s: float = Field(ge=0)


class TaskOutcome(BaseModel):
    """A task's result plus its metrics.

    ``metrics`` is ``None`` when the task stopped before captioning;
    ``failed_stage`` says where a ``failed`` result stopped.
    """

    model_config = ConfigDict(frozen=True)

    result: VideoResult
    metrics: TaskMetrics | None = None
    failed_stage: Stage | None = None


class PreprocessOutcome(BaseModel):
    """Result of fetching and preprocessing one task without any model call.

    ``ok`` outcomes carry metrics; failed ones carry a safe ``error`` and the
    ``failed_stage``. The encoded images are not kept.
    """

    model_config = ConfigDict(frozen=True)

    task_id: str
    status: Literal["ok", "failed"]
    metrics: PreprocessMetrics | None = None
    error: str | None = None
    failed_stage: Stage | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status == "ok" and (self.metrics is None or self.error or self.failed_stage):
            raise ValueError("an ok outcome needs metrics and no error")
        if self.status == "failed" and not (self.error and self.error.strip() and self.failed_stage):
            raise ValueError("a failed outcome needs an error and a failed_stage")
        return self

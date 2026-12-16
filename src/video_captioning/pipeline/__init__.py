"""Caption pipeline: orchestration of storage, preprocessing and inference.

    from video_captioning.config import load_pipeline_config
    from video_captioning.pipeline import Pipeline, VideoTask

    async with Pipeline.from_config(load_pipeline_config()) as pipeline:
        results = await pipeline.run([VideoTask(task_id="v1", video_url="https://...")])

``Pipeline(analyzer, captioner, videos=...)`` composes the same pipeline from
injected parts (see :mod:`video_captioning.pipeline.contracts`).
"""

from video_captioning.config import ConcurrencyConfig
from video_captioning.pipeline.contracts import Analyzer, CaptionWriter, PreprocessFn, VideoSource
from video_captioning.pipeline.errors import public_error, redact
from video_captioning.pipeline.metrics import (
    PreprocessMetrics,
    PreprocessOutcome,
    Stage,
    TaskMetrics,
    TaskOutcome,
)
from video_captioning.pipeline.pipeline import ClientFactory, Pipeline
from video_captioning.schemas import CaptionResult, InvalidTask, VideoResult, VideoTask

__all__ = [
    "Analyzer",
    "CaptionResult",
    "CaptionWriter",
    "ClientFactory",
    "ConcurrencyConfig",
    "InvalidTask",
    "Pipeline",
    "PreprocessFn",
    "PreprocessMetrics",
    "PreprocessOutcome",
    "Stage",
    "TaskMetrics",
    "TaskOutcome",
    "VideoResult",
    "VideoSource",
    "VideoTask",
    "public_error",
    "redact",
]

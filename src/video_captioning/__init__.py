"""Video analysis and styled caption generation.

Public library entry points:

- :class:`Pipeline`, :func:`load_pipeline_config`, :class:`PipelineConfig` — end-to-end
  async orchestration of fetching, preprocessing, VLM analysis and captioning.
- :class:`VideoProcessor`, :class:`PreprocessingConfig` — standalone offline frame
  sampling and grid/frame encoding (no API keys required).
- :class:`VideoTask`, :class:`InvalidTask`, :class:`VideoResult`, :class:`CaptionResult`,
  :func:`read_tasks`, :func:`write_results`, :class:`VideoStore` — input/output contracts
  and storage helpers.

Importing :mod:`video_captioning` neither imports HTTP/model SDKs nor configures logging.
"""

from video_captioning.config import (
    ConcurrencyConfig,
    ConfigError,
    PipelineConfig,
    load_pipeline_config,
)
from video_captioning.pipeline import (
    Pipeline,
    PreprocessMetrics,
    PreprocessOutcome,
    TaskMetrics,
    TaskOutcome,
)
from video_captioning.preprocessing import (
    PreprocessedVideo,
    PreprocessingConfig,
    PreprocessingError,
    VideoProcessor,
)
from video_captioning.schemas import (
    CaptionResult,
    InvalidTask,
    TaskStatus,
    VideoMetadata,
    VideoResult,
    VideoTask,
)
from video_captioning.storage import (
    VideoStore,
    read_tasks,
    write_results,
)

__all__ = [
    "CaptionResult",
    "ConcurrencyConfig",
    "ConfigError",
    "InvalidTask",
    "Pipeline",
    "PipelineConfig",
    "PreprocessMetrics",
    "PreprocessOutcome",
    "PreprocessedVideo",
    "PreprocessingConfig",
    "PreprocessingError",
    "TaskMetrics",
    "TaskOutcome",
    "TaskStatus",
    "VideoMetadata",
    "VideoProcessor",
    "VideoResult",
    "VideoStore",
    "VideoTask",
    "load_pipeline_config",
    "read_tasks",
    "write_results",
]

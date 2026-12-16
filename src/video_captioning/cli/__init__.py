"""Command-line entry points for ``video-caption``."""

from video_captioning.cli.main import (
    SamplingMethodOption,
    UploadModeOption,
    app,
    cli,
    config_app,
    run_pipeline,
)
from video_captioning.cli.paths import (
    CONTAINER_INPUT_PATH,
    CONTAINER_OUTPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_TASKS_PATH,
    DEFAULT_VIDEOS_DIR,
    _default_output_path,
    _default_tasks_path,
    _project_root,
)
from video_captioning.cli_logging import configure_cli_logging

main = run_pipeline

__all__ = [
    "CONTAINER_INPUT_PATH",
    "CONTAINER_OUTPUT_PATH",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_TASKS_PATH",
    "DEFAULT_VIDEOS_DIR",
    "SamplingMethodOption",
    "UploadModeOption",
    "_default_output_path",
    "_default_tasks_path",
    "_project_root",
    "app",
    "cli",
    "config_app",
    "configure_cli_logging",
    "main",
    "run_pipeline",
]

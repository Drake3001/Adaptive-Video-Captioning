"""Command-line entry point for the video caption workflow."""

import asyncio
from pathlib import Path

import fire
import structlog

from video_captioning.config import load_pipeline_config
from video_captioning.io.api import configure_logging, load_input
from video_captioning.io.output import write_json
from video_captioning.schemas import dump_results
from video_captioning.workflow.application import caption_videos

log = structlog.get_logger(__name__)

CONTAINER_INPUT_PATH = Path("/input/tasks.json")
CONTAINER_OUTPUT_PATH = Path("/output/results.json")
DEFAULT_TASKS_PATH = Path("input/tasks.json")
DEFAULT_OUTPUT_PATH = Path("output/results.json")
DEFAULT_VIDEOS_DIR = Path("videos")


def _project_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    return Path.cwd()


def _default_tasks_path(project_root: Path) -> Path:
    if CONTAINER_INPUT_PATH.is_file():
        return CONTAINER_INPUT_PATH
    return project_root / DEFAULT_TASKS_PATH


def _default_output_path(project_root: Path) -> Path:
    if CONTAINER_OUTPUT_PATH.parent.is_dir():
        return CONTAINER_OUTPUT_PATH
    return project_root / DEFAULT_OUTPUT_PATH


def main(
    config: str | None = None,
    tasks: str | None = None,
    output: str | None = None,
    videos_dir: str | None = None,
    skip_download: bool = False,
) -> None:
    """Caption the videos listed in a tasks file.

    Args:
        config: Pipeline YAML. Default: a mounted /config/pipeline.yaml, else
            config/pipeline.yaml. An explicit path must exist.
        tasks: Tasks JSON. Default: /input/tasks.json if present, else input/tasks.json.
        output: Results JSON. Default: /output/results.json if /output exists,
            else output/results.json.
        videos_dir: Download directory (or location of local videos). Default: videos/.
        skip_download: Use existing videos_dir/{task_id}{ext} files instead of downloading.

    Default paths are relative to the project root; explicit paths to the current directory.
    """
    configure_logging()
    project_root = _project_root()
    cfg = load_pipeline_config(Path(config) if config is not None else None, project_root=project_root)
    tasks_path = Path(tasks) if tasks is not None else _default_tasks_path(project_root)
    output_path = Path(output) if output is not None else _default_output_path(project_root)
    videos_path = Path(videos_dir) if videos_dir is not None else project_root / DEFAULT_VIDEOS_DIR

    entries = load_input(tasks_path)
    results = asyncio.run(
        caption_videos(cfg, entries, videos_dir=videos_path, skip_download=skip_download)
    )
    write_json(dump_results(results), output_path)
    log.info(
        "workflow_complete",
        task_count=len(results),
        failed=sum(result.status == "failed" for result in results),
        partial=sum(result.status == "partial" for result in results),
        output_path=str(output_path),
    )


def cli() -> None:
    fire.Fire(main)


if __name__ == "__main__":
    cli()

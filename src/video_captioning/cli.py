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


def _project_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    return Path.cwd()


def main(config: str | None = None) -> None:
    """Run the caption workflow (default config: config/pipeline.yaml).

    Without --config, a mounted /config/pipeline.yaml takes precedence.
    An existing /input/tasks.json replaces input.tasks; if /output exists,
    results are written to /output/results.json.
    """
    configure_logging()
    cfg = load_pipeline_config(Path(config) if config is not None else None, project_root=_project_root())
    tasks_path = CONTAINER_INPUT_PATH if CONTAINER_INPUT_PATH.is_file() else cfg.input.tasks
    output_path = CONTAINER_OUTPUT_PATH if CONTAINER_OUTPUT_PATH.parent.is_dir() else cfg.output.path

    tasks = load_input(tasks_path)
    results = asyncio.run(caption_videos(cfg, tasks))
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

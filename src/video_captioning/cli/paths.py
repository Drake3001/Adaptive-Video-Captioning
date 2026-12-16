"""Default container and local path resolution for CLI commands."""

from __future__ import annotations

from pathlib import Path

CONTAINER_INPUT_PATH = Path("/input/tasks.json")
CONTAINER_OUTPUT_PATH = Path("/output/results.json")
DEFAULT_TASKS_PATH = Path("input/tasks.json")
DEFAULT_OUTPUT_PATH = Path("output/results.json")
DEFAULT_VIDEOS_DIR = Path("videos")


def _project_root() -> Path:
    source_root = Path(__file__).resolve().parents[3]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    return Path.cwd()


def _default_tasks_path(project_root: Path) -> Path:
    import video_captioning.cli as cli_pkg

    if cli_pkg.CONTAINER_INPUT_PATH.is_file():
        return cli_pkg.CONTAINER_INPUT_PATH
    return project_root / DEFAULT_TASKS_PATH


def _default_output_path(project_root: Path) -> Path:
    import video_captioning.cli as cli_pkg

    if cli_pkg.CONTAINER_OUTPUT_PATH.parent.is_dir():
        return cli_pkg.CONTAINER_OUTPUT_PATH
    return project_root / DEFAULT_OUTPUT_PATH

"""Read task lists from JSON."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from video_captioning.schemas import InvalidTask, VideoTask, parse_tasks

log = structlog.get_logger(__name__)


def read_tasks(file_path: str | Path) -> list[VideoTask | InvalidTask]:
    """Read and validate a JSON list of tasks.

    Invalid records (including repeated task ids) are returned as
    :class:`InvalidTask` at their position, so one bad record does not abort
    the batch. A missing file or a non-list document raises.
    """
    path = Path(file_path)
    log.info("reading_input", path=str(path))

    if not path.exists():
        log.error("input_file_not_found", path=str(path))
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    tasks = parse_tasks(data)
    for entry in tasks:
        if isinstance(entry, InvalidTask):
            log.error("invalid_task", index=entry.index, task_id=entry.task_id, error=entry.error)

    log.info("input_loaded", count=len(tasks))
    return tasks

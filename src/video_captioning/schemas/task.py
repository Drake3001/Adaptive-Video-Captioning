"""Input task contract: one video to caption."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

TASK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
"""Task ids become file names (``videos/{task_id}.mp4``), so path separators are rejected."""

StyleName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class VideoTask(BaseModel):
    """A validated captioning request. Unknown input fields are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    task_id: Annotated[str, StringConstraints(strip_whitespace=True, pattern=TASK_ID_PATTERN)]
    video_url: str
    styles: Annotated[list[StyleName], Field(min_length=1)] | None = None

    @field_validator("video_url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        value = value.strip()
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("video_url must be an absolute http(s) URL")
        return value

    @field_validator("styles")
    @classmethod
    def _check_unique_styles(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("styles must not contain duplicates")
        return value


class InvalidTask(BaseModel):
    """An input record that failed validation; reported as a failed result, never processed."""

    model_config = ConfigDict(frozen=True)

    index: int
    task_id: str
    error: str


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'task'}: {item['msg']}"
        for item in error.errors(include_url=False)
    )


def parse_tasks(data: Any) -> list[VideoTask | InvalidTask]:
    """Validate raw task records, isolating per-record failures.

    Raises ``ValueError`` only when ``data`` is not a list. Each invalid record is
    returned as an :class:`InvalidTask` at its original position.
    """
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of task objects")

    parsed: list[VideoTask | InvalidTask] = []
    for index, item in enumerate(data):
        try:
            parsed.append(VideoTask.model_validate(item))
        except ValidationError as error:
            raw_id = item.get("task_id") if isinstance(item, dict) else None
            task_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else f"#{index}"
            parsed.append(InvalidTask(index=index, task_id=task_id, error=_describe(error)))
    return parsed


def require_valid_tasks(entries: Sequence[VideoTask | InvalidTask]) -> list[VideoTask]:
    """Return the tasks if all are valid, otherwise raise ``ValueError`` listing the failures."""
    tasks: list[VideoTask] = []
    problems: list[str] = []
    for position, entry in enumerate(entries):
        if isinstance(entry, VideoTask):
            tasks.append(entry)
        elif isinstance(entry, InvalidTask):
            problems.append(f"[{entry.index}] {entry.task_id}: {entry.error}")
        else:
            problems.append(f"[{position}] expected VideoTask, got {type(entry).__name__}")
    if problems:
        raise ValueError(f"Invalid tasks: {'; '.join(problems)}")
    return tasks

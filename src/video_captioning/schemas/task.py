"""Input task contract: one video to caption."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)

TASK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
"""Task ids become file names (``videos/{task_id}.mp4``), so path separators are rejected."""

_TASK_ID_RE = re.compile(TASK_ID_PATTERN)
_HTTP_URL = TypeAdapter(HttpUrl)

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
        """Validate with Pydantic's HTTP(S) URL rules but keep the original string.

        The normalised form may re-encode the path or query, which would break
        signed URLs, so only the stripped input is stored and later downloaded.
        """
        value = value.strip()
        try:
            _HTTP_URL.validate_python(value)
        except ValidationError as error:
            reason = error.errors(include_url=False)[0]["msg"]
            raise ValueError(f"video_url must be an absolute http(s) URL ({reason})") from None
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

    Raises ``ValueError`` only when ``data`` is not a list. Each invalid record,
    including a repeated task id (see :func:`reject_duplicate_ids`), is
    returned as an :class:`InvalidTask` at its original position.
    """
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of task objects")

    parsed: list[VideoTask | InvalidTask] = []
    for index, item in enumerate(data):
        try:
            parsed.append(VideoTask.model_validate(item))
        except ValidationError as error:
            parsed.append(InvalidTask(index=index, task_id=_safe_task_id(item, index), error=_describe(error)))
    return reject_duplicate_ids(parsed)


def reject_duplicate_ids(
    entries: Sequence[VideoTask | InvalidTask],
) -> list[VideoTask | InvalidTask]:
    """Report every entry whose id repeats an earlier entry's id as ``#{index}``.

    The first entry with an id owns it, valid or not, so every id appears at
    most once in the results. Ids name the downloaded file, so they are
    compared case-insensitively (case-folding filesystems). A repeated valid
    task becomes an :class:`InvalidTask`; a repeated invalid one keeps its
    error. ``index`` is the position in ``entries``. Other entries are
    returned unchanged and in order.
    """
    first_index: dict[str, int] = {}
    checked: list[VideoTask | InvalidTask] = []
    for index, entry in enumerate(entries):
        key = entry.task_id.casefold()
        if key not in first_index:
            first_index[key] = index
        elif isinstance(entry, VideoTask):
            entry = InvalidTask(
                index=index,
                task_id=f"#{index}",
                error=f"task_id: duplicate of the task at index {first_index[key]}",
            )
        else:
            entry = entry.model_copy(update={"task_id": f"#{index}"})
        checked.append(entry)
    return checked


def _safe_task_id(item: Any, index: int) -> str:
    """Echo the raw id only when it is itself valid; otherwise use the position."""
    raw_id = item.get("task_id") if isinstance(item, dict) else None
    if isinstance(raw_id, str) and _TASK_ID_RE.fullmatch(raw_id.strip()):
        return raw_id.strip()
    return f"#{index}"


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

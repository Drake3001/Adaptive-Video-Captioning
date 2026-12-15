"""Output contract: per-video status and per-style captions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator

TaskStatus = Literal["success", "partial", "failed"]

ALL_STYLES_FAILED = "All caption styles failed"


class CaptionResult(BaseModel):
    """One style's outcome: exactly one of ``text`` or ``error`` is set."""

    model_config = ConfigDict(frozen=True)

    style: str
    text: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _text_xor_error(self) -> Self:
        if (self.text is None) == (self.error is None):
            raise ValueError("CaptionResult needs exactly one of 'text' or 'error'")
        if self.text is not None and not self.text.strip():
            raise ValueError("caption text must not be empty")
        if self.error is not None and not self.error.strip():
            raise ValueError("caption error must not be empty")
        return self

    @property
    def ok(self) -> bool:
        return self.error is None


def status_for(captions: Sequence[CaptionResult]) -> TaskStatus:
    succeeded = sum(caption.ok for caption in captions)
    if succeeded == 0:
        return "failed"
    return "success" if succeeded == len(captions) else "partial"


class VideoResult(BaseModel):
    """Result for one input task.

    ``status`` must agree with ``captions``; ``error`` is a short non-empty summary
    that is present exactly when the task failed (per-style details stay on the
    captions).
    """

    model_config = ConfigDict(frozen=True)

    task_id: str
    status: TaskStatus
    captions: list[CaptionResult]
    error: str | None = None

    @model_validator(mode="after")
    def _consistent_status(self) -> Self:
        expected = status_for(self.captions)
        if self.status != expected:
            raise ValueError(f"status '{self.status}' contradicts captions (expected '{expected}')")
        if self.status == "failed" and not (self.error and self.error.strip()):
            raise ValueError("a failed result needs a non-empty error")
        if self.status != "failed" and self.error is not None:
            raise ValueError("error is only allowed on failed results")
        return self

    @classmethod
    def from_captions(cls, task_id: str, captions: Sequence[CaptionResult]) -> VideoResult:
        status = status_for(captions)
        error = ALL_STYLES_FAILED if status == "failed" else None
        return cls(task_id=task_id, status=status, captions=list(captions), error=error)

    @classmethod
    def failure(cls, task_id: str, error: str, styles: Sequence[str] = ()) -> VideoResult:
        """A failed task; each requested style carries the task-level error."""
        return cls(
            task_id=task_id,
            status="failed",
            captions=[CaptionResult(style=style, error=error) for style in styles],
            error=error,
        )


_RESULTS_ADAPTER = TypeAdapter(list[VideoResult])


def dump_results(results: Sequence[VideoResult]) -> list[dict[str, Any]]:
    """JSON-ready representation; unset ``text``/``error`` fields are omitted."""
    return _RESULTS_ADAPTER.dump_python(list(results), mode="json", exclude_none=True)

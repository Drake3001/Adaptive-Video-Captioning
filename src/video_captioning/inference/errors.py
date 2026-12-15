"""Errors raised by the inference layer and safe descriptions of request failures."""

from __future__ import annotations

from typing import Literal

FailureKind = Literal["status", "timeout", "connection", "other"]


class ModelConfigError(ValueError):
    """Model client configuration is missing or invalid (e.g. no API key)."""


class ModelRequestError(RuntimeError):
    """A model API request failed or could not be built.

    For SDK failures the safe fields ``category`` (SDK exception class name),
    ``kind`` and ``status_code`` describe what happened. The SDK exception
    itself is neither the message, the ``__cause__`` nor the ``__context__``:
    its text and request/response objects can carry provider payloads, so it
    must not appear in tracebacks. Errors raised by this package itself have
    ``category``/``kind`` of ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        category: str | None = None,
        kind: FailureKind | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.kind = kind
        self.status_code = status_code

    @classmethod
    def from_sdk_error(cls, error: BaseException) -> ModelRequestError:
        """Safe replacement for an SDK exception, built from its type and status code.

        Raise it outside the ``except`` block (or ``from None``) so the SDK
        exception is not chained.
        """
        import openai  # only once an SDK error exists, i.e. the SDK is in use

        kind: FailureKind
        status_code: int | None = None
        if isinstance(error, openai.APIStatusError):
            kind = "status"
            code = getattr(error, "status_code", None)
            status_code = code if isinstance(code, int) and not isinstance(code, bool) else None
        elif isinstance(error, openai.APITimeoutError):
            kind = "timeout"
        elif isinstance(error, openai.APIConnectionError):
            kind = "connection"
        else:
            kind = "other"
        category = type(error).__name__
        return cls(
            f"Model API request failed: {_describe(kind, category, status_code)}",
            category=category,
            kind=kind,
            status_code=status_code,
        )


class ModelResponseError(RuntimeError):
    """A model API response has an unexpected shape or contains no usable JSON."""


def request_failure_reason(error: ModelRequestError) -> str | None:
    """Short reason from the error's safe fields (status code, timeout,
    connection); ``None`` when it was raised by this package itself rather
    than for an SDK failure. Never reads exception text."""
    if error.kind is None:
        return None
    return _describe(error.kind, error.category, error.status_code)


def _describe(kind: FailureKind, category: str | None, status_code: int | None) -> str:
    if kind == "status":
        status = f"HTTP {status_code}" if status_code is not None else "HTTP error"
        return f"{status} ({category})"
    if kind == "timeout":
        return "timeout"
    if kind == "connection":
        return "connection error"
    return f"request failed ({category})"

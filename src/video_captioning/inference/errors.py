"""Errors raised by the inference layer and safe descriptions of request failures."""

from __future__ import annotations

import openai


class ModelConfigError(ValueError):
    """Model client configuration is missing or invalid (e.g. no API key)."""


class ModelRequestError(RuntimeError):
    """A model API request failed or could not be built."""


class ModelResponseError(RuntimeError):
    """A model API response has an unexpected shape or contains no usable JSON."""


def request_failure_reason(error: ModelRequestError) -> str | None:
    """Short reason derived from the SDK exception behind ``error`` (status code,
    timeout, connection), without SDK message text; ``None`` when the error was
    raised by this package itself rather than by the SDK."""
    cause = error.__cause__
    if cause is None:
        return None
    if isinstance(cause, openai.APIStatusError):
        return f"HTTP {cause.status_code} ({type(cause).__name__})"
    if isinstance(cause, openai.APITimeoutError):
        return "timeout"
    if isinstance(cause, openai.APIConnectionError):
        return "connection error"
    return f"request failed ({type(cause).__name__})"

"""Errors raised by the inference layer and safe descriptions of request failures."""

from __future__ import annotations

import openai


class ModelConfigError(ValueError):
    """Model client configuration is missing or invalid (e.g. no API key)."""


class ModelRequestError(RuntimeError):
    """A model API request failed or could not be built.

    ``category`` and ``status_code`` describe an SDK failure without any provider
    text (``None`` for errors raised by this package itself); the SDK exception
    stays available as ``__cause__``.
    """

    def __init__(
        self, message: str, *, category: str | None = None, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code

    @classmethod
    def from_sdk_error(cls, error: BaseException) -> ModelRequestError:
        """Wrap an SDK exception; the message never includes the provider's text.

        Raise the result ``from error`` to keep the original exception as cause.
        """
        reason = sdk_failure_reason(error)
        status = error.status_code if isinstance(error, openai.APIStatusError) else None
        return cls(
            f"Model API request failed: {reason}",
            category=type(error).__name__,
            status_code=status,
        )


class ModelResponseError(RuntimeError):
    """A model API response has an unexpected shape or contains no usable JSON."""


def sdk_failure_reason(error: BaseException) -> str:
    """Short reason for an SDK exception (status code, timeout, connection) built
    from its type and status only, never from its message."""
    if isinstance(error, openai.APIStatusError):
        return f"HTTP {error.status_code} ({type(error).__name__})"
    if isinstance(error, openai.APITimeoutError):
        return "timeout"
    if isinstance(error, openai.APIConnectionError):
        return "connection error"
    return f"request failed ({type(error).__name__})"


def request_failure_reason(error: ModelRequestError) -> str | None:
    """Short reason derived from the SDK exception behind ``error`` (status code,
    timeout, connection), without SDK message text; ``None`` when the error was
    raised by this package itself rather than by the SDK."""
    cause = error.__cause__
    if cause is None:
        return None
    return sdk_failure_reason(cause)

"""Validation of generation parameters passed explicitly to a model client."""

from __future__ import annotations

import math

from video_captioning.inference.errors import ModelRequestError


def check_generation_params(
    temperature: float | None,
    max_tokens: int | None,
    timeout_seconds: float | None,
    *,
    error: type[Exception] = ModelRequestError,
) -> None:
    """Reject non-finite or out-of-range values before they reach the SDK;
    ``None`` means "use the default" and is always accepted."""
    if temperature is not None and not (
        _is_number(temperature) and math.isfinite(temperature) and 0 <= temperature <= 2
    ):
        raise error("temperature must be a finite number between 0 and 2")
    if max_tokens is not None and not (
        isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0
    ):
        raise error("max_tokens must be a positive integer")
    if timeout_seconds is not None and not (
        _is_number(timeout_seconds) and math.isfinite(timeout_seconds) and timeout_seconds > 0
    ):
        raise error("timeout_seconds must be a finite number greater than 0")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

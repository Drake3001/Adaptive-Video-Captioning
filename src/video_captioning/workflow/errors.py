"""Turn exceptions into short, safe messages for results, reports and logs.

Raw exception text can carry signed URLs, query strings, request payloads or
provider responses. At the boundary only an error category plus, for messages
this package writes itself, a redacted and truncated description is kept.
"""

from __future__ import annotations

import re
import socket
from urllib.error import HTTPError, URLError

import openai

from video_captioning.models.config import ModelConfigError
from video_captioning.models.types import ModelRequestError, ModelResponseError
from video_captioning.preprocessing.types import PreprocessingError
from video_captioning.schemas import AnalysisValidationError

MAX_MESSAGE_LENGTH = 300

_URL_RE = re.compile(r"\b(https?)://([^/\s?#'\"<>]+)[^\s'\"<>]*", re.IGNORECASE)
_SECRET_RES = (
    re.compile(r"(?i)\bbearer\s+[^\s'\"]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"\bfw_[A-Za-z0-9]{6,}"),
    re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|token|signature|sig|x-goog-[a-z-]+)=[^\s&'\"]+"),
)
# Messages written by this package: safe to show after redaction.
_OWN_ERRORS = (
    PreprocessingError,
    ModelResponseError,
    AnalysisValidationError,
    ModelConfigError,
)


def redact(text: str) -> str:
    """Drop URL paths/queries (keep scheme and host), mask secrets and truncate."""
    text = _URL_RE.sub(lambda m: f"{m.group(1)}://{m.group(2)}/…", text)
    for pattern in _SECRET_RES:
        text = pattern.sub("[REDACTED]", text)
    text = " ".join(text.split())
    if len(text) > MAX_MESSAGE_LENGTH:
        text = text[: MAX_MESSAGE_LENGTH - 1] + "…"
    return text


def _model_request_reason(error: ModelRequestError) -> str:
    cause = error.__cause__
    if isinstance(cause, openai.APIStatusError):
        return f"HTTP {cause.status_code} ({type(cause).__name__})"
    if isinstance(cause, openai.APITimeoutError):
        return "timeout"
    if isinstance(cause, openai.APIConnectionError):
        return "connection error"
    if cause is None:
        return redact(str(error)) or "request failed"
    return f"request failed ({type(cause).__name__})"


def public_error(error: BaseException) -> str:
    """A concise ``Category: detail`` description without sensitive content."""
    if isinstance(error, HTTPError):
        return f"DownloadError: HTTP {error.code}"
    if isinstance(error, (TimeoutError, socket.timeout)):
        return "DownloadError: timeout"
    if isinstance(error, URLError):
        return f"DownloadError: network error ({type(error.reason).__name__})"
    if isinstance(error, FileNotFoundError):
        return "VideoNotFound: local video file is missing"
    if isinstance(error, ModelRequestError):
        return f"ModelRequestError: {_model_request_reason(error)}"
    if isinstance(error, _OWN_ERRORS):
        detail = redact(str(error))
        return f"{type(error).__name__}: {detail}" if detail else type(error).__name__
    return type(error).__name__

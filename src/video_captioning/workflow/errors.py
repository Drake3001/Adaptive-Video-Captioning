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

_URL_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9+.-]*)://([^\s'\"<>]*)")
_HOST_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(?::\d{1,5})?")
_SECRET_RES = (
    # ``user:password@`` left over when whitespace split a malformed URL.
    re.compile(r"[^\s/@'\"<>]+:[^\s/@'\"<>]*@"),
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


def _redact_url(match: re.Match[str]) -> str:
    """``scheme://host[:port]/…``; userinfo, path, query and fragment are dropped.

    Everything up to the last ``@`` before the query/fragment counts as userinfo,
    so malformed credentials (extra ``@``, ``/`` or ``:``) are dropped as well.
    Anything that does not look like a plain host is replaced entirely.
    """
    scheme, rest = match.group(1), match.group(2)
    authority = re.split(r"[?#]", rest, maxsplit=1)[0].rpartition("@")[2]
    host = authority.split("/", 1)[0]
    if not _HOST_RE.fullmatch(host):
        host = "[REDACTED]"
    return f"{scheme}://{host}/…"


def redact(text: str) -> str:
    """Drop URL userinfo, paths and queries (keep scheme and host), mask secrets, truncate."""
    text = _URL_RE.sub(_redact_url, text)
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

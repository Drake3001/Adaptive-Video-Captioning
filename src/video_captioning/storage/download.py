"""Atomic, bounded and cancellable video downloads.

A download writes to a private temporary file next to the target and renames
it into place only after the whole body was read and checked. The rules:

- ``timeout_seconds`` limits socket inactivity. We use ``read1`` when available
  to avoid waiting for a full buffer. HTTP headers and chunk trailers may
  still require multiple socket reads before control returns.
- ``deadline_seconds`` is checked between reads, after EOF and before
  publication. Expired downloads are discarded. The deadline cannot
  interrupt a blocking HTTP operation or guarantee a return time.
- When the server declares ``Content-Length``, a body of a different size is
  rejected (:class:`DownloadIncomplete`): a truncated response never replaces
  a good file.
- ``cancel`` is checked between reads and, under a process-wide lock, right
  before the rename (see :func:`download_video` for the exact boundary).
- On any failure, timeout or cancellation the temporary ``.part`` file is
  removed and an existing target file is left untouched.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse
from urllib.request import urlopen

import structlog

log = structlog.get_logger(__name__)

CHUNK_SIZE = 1024 * 1024
DEFAULT_VIDEO_EXT = ".mp4"
SOCKET_TIMEOUT_SECONDS = 30.0
"""Socket inactivity limit for connecting and for each socket read (one HTTP
operation may perform several reads)."""
DOWNLOAD_DEADLINE_SECONDS = 15 * 60.0
"""A download that is past this time at a check (between reads, at end of file,
before publishing) is discarded; it is not a bound on when the call returns."""
TEMP_PREFIX = ".dl-"
TEMP_SUFFIX = ".part"
"""Temporary files are ``.dl-<random>.part``: short and independent of the target name."""

_PUBLISH_LOCK = threading.Lock()
"""Makes "check cancellation and deadline, then rename into place" atomic between workers."""


class DownloadError(Exception):
    """A download failed for a reason this module detected; the message is safe to show."""


class DownloadCancelled(DownloadError):
    """The download was cancelled through its ``cancel`` event; nothing was published."""


class DownloadIncomplete(DownloadError):
    """The body did not match the declared ``Content-Length``; nothing was published."""


def extension_from_url(url: str) -> str:
    """The lowercased extension of the URL path, ``.mp4`` when there is none."""
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix else DEFAULT_VIDEO_EXT


def _declared_length(response: object) -> int | None:
    headers = getattr(response, "headers", None)
    value = headers.get("Content-Length") if headers is not None else None
    try:
        length = int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return length if length is not None and length >= 0 else None


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled("download cancelled")


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("download exceeded its time limit")


def _copy_body(
    response: object,
    out: BinaryIO,
    *,
    cancel: threading.Event | None,
    deadline: float,
) -> int:
    """Copy the response body to ``out``; return the number of bytes written."""
    read = getattr(response, "read1", None) or response.read  # type: ignore[attr-defined]
    expected = _declared_length(response)
    written = 0
    while True:
        _check_cancel(cancel)
        _check_deadline(deadline)
        chunk = read(CHUNK_SIZE)
        _check_deadline(deadline)
        if not chunk:
            break
        out.write(chunk)
        written += len(chunk)
        if expected is not None and written > expected:
            raise DownloadIncomplete("response body is longer than its Content-Length")
    if expected is not None and written != expected:
        raise DownloadIncomplete(f"response body ended after {written} of {expected} bytes")
    return written


def snapshot_file(source: Path, target: Path) -> None:
    """Make ``target`` a private copy of ``source``'s current content.

    A hard link when the filesystem allows it (no data is copied, and a later
    replacement of ``source`` does not change ``target``), else a full copy.
    ``target`` must not exist; a failed copy leaves no ``target`` behind.
    """
    try:
        os.link(source, target)
        return
    except FileNotFoundError:
        raise
    except OSError:
        pass
    try:
        shutil.copyfile(source, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def download_video(
    url: str,
    videos_dir: str | Path,
    filename: str,
    *,
    cancel: threading.Event | None = None,
    timeout_seconds: float = SOCKET_TIMEOUT_SECONDS,
    deadline_seconds: float = DOWNLOAD_DEADLINE_SECONDS,
    snapshot: Path | None = None,
) -> Path:
    """Download ``url`` to ``videos_dir/filename`` atomically (see the module docs).

    Cancellation boundary: ``cancel`` and the deadline are checked under a
    process-wide lock immediately before ``os.replace``. If neither has fired
    at that point the rename happens and the call returns the path, even if
    ``cancel`` is set a moment later: a single rename cannot be interrupted
    halfway, so the published file is always a complete, checked body. If
    either has fired, nothing is published. Because the check and the rename
    share the lock, a cancelled worker can never overwrite the file of a newer
    download that published in the meantime.

    With ``snapshot``, that path is made a private copy of the checked body
    (see :func:`snapshot_file`) right before the rename, under the same lock:
    it holds exactly this download's bytes even if another download replaces
    the published file at once. The caller owns and removes it; it is removed
    here only if publishing fails.
    """
    directory = Path(videos_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / filename
    log.info("downloading_video", host=urlparse(url).hostname or "unknown", path=str(output_path))

    deadline = time.monotonic() + deadline_seconds
    fd, temp_name = tempfile.mkstemp(dir=directory, prefix=TEMP_PREFIX, suffix=TEMP_SUFFIX)
    temp_path = Path(temp_name)
    published = False
    try:
        with os.fdopen(fd, "wb") as out:
            with urlopen(url, timeout=timeout_seconds) as response:
                size = _copy_body(response, out, cancel=cancel, deadline=deadline)
            out.flush()
            os.fsync(out.fileno())
        with _PUBLISH_LOCK:
            _check_cancel(cancel)
            _check_deadline(deadline)
            if snapshot is not None:
                snapshot_file(temp_path, snapshot)
            os.replace(temp_path, output_path)
            published = True
    finally:
        if not published:
            temp_path.unlink(missing_ok=True)
            if snapshot is not None:
                snapshot.unlink(missing_ok=True)

    log.info("video_downloaded", path=str(output_path), size_bytes=size)
    return output_path

import os
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import structlog

from video_captioning.schemas import VideoTask

log = structlog.get_logger(__name__)

CHUNK_SIZE = 1024 * 1024
DEFAULT_VIDEO_EXT = ".mp4"
SOCKET_TIMEOUT_SECONDS = 30.0
"""Limit for connecting and for each blocking read of a download."""
DOWNLOAD_DEADLINE_SECONDS = 15 * 60.0
"""Limit for a whole download; slow but steady transfers stop here."""

_PUBLISH_LOCK = threading.Lock()
"""Makes "check cancellation, then rename into place" atomic between workers."""


class DownloadCancelled(Exception):
    """The download was cancelled through its ``cancel`` event; nothing was published."""


def _extension_from_url(url: str) -> str:
    """Derive a file extension from a video URL, defaulting to .mp4."""
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix else DEFAULT_VIDEO_EXT


def expected_video_path(
    task_id: str,
    url: str,
    videos_dir: str | Path = "videos",
) -> Path:
    """Return the expected local path for a task's downloaded video."""
    return Path(videos_dir) / f"{task_id}{_extension_from_url(url)}"


def download_for_task(
    task_id: str,
    url: str,
    videos_dir: str | Path = "videos",
    *,
    cancel: threading.Event | None = None,
) -> Path:
    """Download a task video and save it as videos/{task_id}{ext}."""
    filename = f"{task_id}{_extension_from_url(url)}"
    return download_video(url, videos_dir=videos_dir, filename=filename, cancel=cancel)


def resolve_video_path(
    task: VideoTask,
    videos_dir: Path,
    skip_download: bool,
    *,
    cancel: threading.Event | None = None,
) -> Path:
    task_id, url = task.task_id, task.video_url
    if not skip_download:
        return download_for_task(task_id, url, videos_dir, cancel=cancel)

    path = expected_video_path(task_id, url, videos_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Expected video not found: {path}")
    return path


def _log_target(url: str, output_path: Path) -> dict[str, str]:
    """Loggable description of a download: host and local file, never the full URL."""
    return {"host": urlparse(url).hostname or "unknown", "path": str(output_path)}


def download_video(
    url: str,
    videos_dir: str | Path = "videos",
    filename: str | None = None,
    *,
    cancel: threading.Event | None = None,
    timeout_seconds: float = SOCKET_TIMEOUT_SECONDS,
    deadline_seconds: float = DOWNLOAD_DEADLINE_SECONDS,
) -> Path:
    """Download a video from a URL into the videos directory.

    The bytes go to a private temporary file next to the target, which is
    renamed into place only after the whole body was read. A failed, timed out
    or cancelled download therefore never leaves a partial file and never
    replaces an existing one; its temporary file is removed. ``cancel`` is
    checked between chunks and once more, under a lock, right before the
    rename, so a cancelled worker cannot overwrite the result of a newer
    download of the same file.
    """
    directory = Path(videos_dir)
    directory.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = Path(urlparse(url).path).name or "video.mp4"

    output_path = directory / filename
    log.info("downloading_video", **_log_target(url, output_path))

    deadline = time.monotonic() + deadline_seconds
    fd, temp_name = tempfile.mkstemp(dir=directory, prefix=f".{filename}.", suffix=".part")
    temp_path = Path(temp_name)
    published = False
    try:
        with os.fdopen(fd, "wb") as f, urlopen(url, timeout=timeout_seconds) as response:
            while True:
                _check_cancel(cancel)
                if time.monotonic() > deadline:
                    raise TimeoutError("download exceeded its time limit")
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                f.write(chunk)
        with _PUBLISH_LOCK:
            _check_cancel(cancel)
            os.replace(temp_path, output_path)
            published = True
    finally:
        if not published:
            temp_path.unlink(missing_ok=True)

    log.info("video_downloaded", path=str(output_path), size_bytes=output_path.stat().st_size)
    return output_path


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled("download cancelled")

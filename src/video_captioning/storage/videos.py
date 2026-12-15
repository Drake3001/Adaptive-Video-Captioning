"""Where a task's video lives locally: downloaded, or an existing file."""

from __future__ import annotations

import threading
from pathlib import Path

from video_captioning.schemas import VideoTask
from video_captioning.storage.download import (
    DOWNLOAD_DEADLINE_SECONDS,
    SOCKET_TIMEOUT_SECONDS,
    download_video,
    extension_from_url,
)


def expected_video_path(task_id: str, url: str, videos_dir: str | Path) -> Path:
    """``videos_dir/{task_id}{ext}``; ``ext`` comes from the URL path (``.mp4`` by default)."""
    return Path(videos_dir) / f"{task_id}{extension_from_url(url)}"


class VideoStore:
    """Resolves tasks to local video files in one directory.

    With ``download=True`` every fetch downloads the task's URL (atomically, see
    :mod:`video_captioning.storage.download`); otherwise the file must already
    exist as ``{task_id}{ext}``. ``fetch`` blocks and is meant to run in a
    worker thread; ``cancel`` asks a running download to stop.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        download: bool = True,
        timeout_seconds: float = SOCKET_TIMEOUT_SECONDS,
        deadline_seconds: float = DOWNLOAD_DEADLINE_SECONDS,
    ) -> None:
        self.directory = Path(directory)
        self.download = download
        self.timeout_seconds = timeout_seconds
        self.deadline_seconds = deadline_seconds

    def path_for(self, task: VideoTask) -> Path:
        return expected_video_path(task.task_id, task.video_url, self.directory)

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        path = self.path_for(task)
        if self.download:
            return download_video(
                task.video_url,
                self.directory,
                path.name,
                cancel=cancel,
                timeout_seconds=self.timeout_seconds,
                deadline_seconds=self.deadline_seconds,
            )
        if not path.is_file():
            raise FileNotFoundError(f"Expected video not found: {path}")
        return path

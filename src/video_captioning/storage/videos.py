"""Where a task's video lives locally: downloaded, or an existing file."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

from video_captioning.schemas import VideoTask
from video_captioning.storage.download import (
    DOWNLOAD_DEADLINE_SECONDS,
    SOCKET_TIMEOUT_SECONDS,
    download_video,
    extension_from_url,
    snapshot_file,
)

READ_PREFIX = ".read-"
"""Private read snapshots are ``.read-<random>{ext}``: hidden, short and unique."""


def expected_video_path(task_id: str, url: str, videos_dir: str | Path) -> Path:
    """``videos_dir/{task_id}{ext}``; ``ext`` comes from the URL path (``.mp4`` by default)."""
    return Path(videos_dir) / f"{task_id}{extension_from_url(url)}"


class VideoStore:
    """Resolves tasks to local video files in one directory.

    With ``download=True`` every fetch downloads the task's URL and publishes
    it atomically as ``{task_id}{ext}`` (see
    :mod:`video_captioning.storage.download`); otherwise that file must
    already exist. Either way the published file stays in the directory.

    ``fetch`` does not return the published file but a private read snapshot
    of it (``.read-<random>{ext}`` in the same directory: a hard link, or a
    copy where links are unsupported), taken atomically with the publication
    or, for existing files, at fetch time. Its content cannot change while it
    is read, even if another store, pipeline or process downloads the same
    task id into the same directory meanwhile; :meth:`release` removes it.
    Snapshots left behind by a crashed process are ordinary files and may be
    deleted. ``fetch`` blocks and is meant to run in a worker thread;
    ``cancel`` asks a running download to stop.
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
        self._snapshots: set[Path] = set()
        self._lock = threading.Lock()

    def path_for(self, task: VideoTask) -> Path:
        """Where the task's video is published (not the path ``fetch`` returns)."""
        return expected_video_path(task.task_id, task.video_url, self.directory)

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        path = self.path_for(task)
        self.directory.mkdir(parents=True, exist_ok=True)
        snapshot = self.directory / f"{READ_PREFIX}{uuid.uuid4().hex[:16]}{path.suffix}"
        if self.download:
            download_video(
                task.video_url,
                self.directory,
                path.name,
                cancel=cancel,
                timeout_seconds=self.timeout_seconds,
                deadline_seconds=self.deadline_seconds,
                snapshot=snapshot,
            )
        else:
            try:
                snapshot_file(path, snapshot)
            except FileNotFoundError:
                raise FileNotFoundError(f"Expected video not found: {path}") from None
        with self._lock:
            self._snapshots.add(snapshot)
        return snapshot

    def release(self, path: Path) -> None:
        """Remove a snapshot this store returned; other paths are left alone."""
        with self._lock:
            if path not in self._snapshots:
                return
            self._snapshots.discard(path)
        path.unlink(missing_ok=True)

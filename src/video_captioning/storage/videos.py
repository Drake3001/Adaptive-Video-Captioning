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
from video_captioning.storage.snapshot import (
    READ_PREFIX,
    Snapshot,
    remove_snapshot,
    snapshot_for_read,
    snapshot_name,
)

__all__ = ["READ_PREFIX", "VideoStore", "expected_video_path"]


def expected_video_path(task_id: str, url: str, videos_dir: str | Path) -> Path:
    """``videos_dir/{task_id}{ext}``; ``ext`` comes from the URL path (``.mp4`` by default)."""
    return Path(videos_dir) / f"{task_id}{extension_from_url(url)}"


class VideoStore:
    """Resolves tasks to local video files in one directory.

    With ``download=True`` every fetch downloads the task's URL and publishes
    it atomically as ``{task_id}{ext}`` (see
    :mod:`video_captioning.storage.download`); the directory is created if
    needed. With ``download=False`` that file must already exist; the store
    then only reads: it never creates the directory and does not need write
    access to it (a read-only mount or a ``0555`` directory works).

    ``fetch`` does not return the published file but a private read snapshot
    of it (see :mod:`video_captioning.storage.snapshot`): its content cannot
    change while it is read, even if another store, pipeline or process
    publishes the same task id into the same directory meanwhile.

    - Downloads: a ``.read-<random>{ext}`` hard link (or ``0600`` copy) of the
      checked body, taken before the atomic publication.
    - Existing files (symlinks followed): a hard link in the directory; on a
      read-only filesystem the file's real path itself (nothing can change
      it, nothing is copied); otherwise a ``0600`` copy, in a private
      temporary directory if the video directory is not writable.

    Hard links share the file's inode, so writers must replace video files
    atomically (``rename``) rather than modify them in place. :meth:`release`
    removes what ``fetch`` created. Snapshots left behind by a crashed process
    are ordinary files and may be deleted. ``fetch`` blocks and is meant to
    run in a worker thread; ``cancel`` asks a running download to stop.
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
        self._snapshots: dict[Path, Snapshot] = {}
        self._lock = threading.Lock()

    def path_for(self, task: VideoTask) -> Path:
        """Where the task's video is published (not the path ``fetch`` returns)."""
        return expected_video_path(task.task_id, task.video_url, self.directory)

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        path = self.path_for(task)
        if self.download:
            snapshot = Snapshot(self.directory / snapshot_name(path.suffix), owned=True)
            download_video(
                task.video_url,
                self.directory,
                path.name,
                cancel=cancel,
                timeout_seconds=self.timeout_seconds,
                deadline_seconds=self.deadline_seconds,
                snapshot=snapshot.path,
            )
        else:
            try:
                snapshot = snapshot_for_read(path, self.directory)
            except FileNotFoundError:
                raise FileNotFoundError(f"Expected video not found: {path}") from None
        with self._lock:
            self._snapshots[snapshot.path] = snapshot
        return snapshot.path

    def release(self, path: Path) -> None:
        """Remove what ``fetch`` created for ``path``; other paths are left alone."""
        with self._lock:
            snapshot = self._snapshots.pop(path, None)
        if snapshot is not None:
            remove_snapshot(snapshot)

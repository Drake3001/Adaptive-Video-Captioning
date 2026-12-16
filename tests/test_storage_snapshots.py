"""Private read snapshots: read-only video directories, symlinks, link-less
filesystems, cancellation and deadlines while copying, permissions."""

import errno
import io
import os
import shutil
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from video_captioning.schemas import VideoTask
from video_captioning.storage import DownloadCancelled, VideoStore
from video_captioning.storage import download as download_module
from video_captioning.storage import snapshot as snapshot_module
from video_captioning.storage.download import download_video

URL = "https://videos.example.test/v1.mp4"
TASK = VideoTask(task_id="v1", video_url=URL)
IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _no_links(*_args, **_kwargs):
    raise OSError(errno.EOPNOTSUPP, "Operation not supported")


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.videos = self.root / "videos"
        self.videos.mkdir()
        self.addCleanup(self.videos.chmod, 0o755)  # so the temporary directory can be removed
        old_umask = os.umask(0o022)
        self.addCleanup(os.umask, old_umask)

    def leftovers(self) -> list[str]:
        return sorted(p.name for p in self.videos.iterdir() if p.name.startswith((".read-", ".dl-")))


class ReadOnlyStoreTests(Base):
    def test_missing_directory_is_not_created_by_reading(self) -> None:
        store = VideoStore(self.root / "absent", download=False)
        with self.assertRaisesRegex(FileNotFoundError, "Expected video not found"):
            store.fetch(TASK)
        self.assertFalse((self.root / "absent").exists())

    @unittest.skipIf(IS_ROOT, "root ignores directory permissions")
    def test_0555_directory_is_read_through_a_private_temporary_copy(self) -> None:
        (self.videos / "v1.mp4").write_bytes(b"OLD")
        self.videos.chmod(0o555)
        store = VideoStore(self.videos, download=False)
        path = store.fetch(TASK)
        self.assertNotEqual(path.parent, self.videos)
        self.assertEqual((path.read_bytes(), _mode(path), _mode(path.parent)), (b"OLD", 0o600, 0o700))
        self.assertEqual(sorted(p.name for p in self.videos.iterdir()), ["v1.mp4"])
        store.release(path)
        self.assertFalse(path.parent.exists())

    @unittest.skipIf(IS_ROOT, "root ignores directory permissions")
    def test_0555_directory_with_a_symlink_keeps_the_old_target_content(self) -> None:
        data = self.root / "data"
        data.mkdir()
        (data / "a.mp4").write_bytes(b"OLD")
        (self.videos / "v1.mp4").symlink_to(data / "a.mp4")
        self.videos.chmod(0o555)
        store = VideoStore(self.videos, download=False)
        path = store.fetch(TASK)
        (data / "new").write_bytes(b"NEW")
        os.replace(data / "new", data / "a.mp4")  # the link's target is replaced atomically
        self.assertFalse(path.is_symlink())
        self.assertEqual(path.read_bytes(), b"OLD")
        store.release(path)

    def test_swapping_the_symlink_does_not_change_the_snapshot(self) -> None:
        (self.root / "a.mp4").write_bytes(b"AAAA")
        (self.root / "b.mp4").write_bytes(b"BBBB")
        (self.videos / "v1.mp4").symlink_to(self.root / "a.mp4")
        store = VideoStore(self.videos, download=False)
        path = store.fetch(TASK)
        (self.videos / "next").symlink_to(self.root / "b.mp4")
        os.replace(self.videos / "next", self.videos / "v1.mp4")
        self.assertFalse(path.is_symlink())
        self.assertEqual(path.read_bytes(), b"AAAA")
        self.assertEqual((self.videos / "v1.mp4").read_bytes(), b"BBBB")
        store.release(path)
        self.assertEqual(self.leftovers(), [])
        self.assertEqual((self.root / "a.mp4").read_bytes(), b"AAAA")

    def test_read_only_mount_survives_replace_through_writable_alias(self) -> None:
        source = self.videos / "v1.mp4"
        source.write_bytes(b"OLD")
        store = VideoStore(self.videos, download=False)
        real_copy = snapshot_module.private_copy

        def copy(fd: int, target: Path) -> None:
            if target.parent == self.videos:
                raise OSError(errno.EROFS, "Read-only")
            real_copy(fd, target)

        with (
            patch.object(snapshot_module.os, "link", side_effect=OSError(errno.EROFS, "Read-only")),
            patch.object(snapshot_module, "private_copy", copy),
            patch.object(os, "fstatvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)),
        ):
            path = store.fetch(TASK)
        try:
            self.assertEqual(path.read_bytes(), b"OLD")
            replacement = self.root / "replacement"
            replacement.write_bytes(b"NEW")
            os.replace(replacement, source)
            self.assertEqual(path.read_bytes(), b"OLD")
        finally:
            store.release(path)
        self.assertEqual(source.read_bytes(), b"NEW")
        self.assertFalse(path.exists())

    def test_unwritable_directory_falls_back_to_a_temporary_copy(self) -> None:
        (self.videos / "v1.mp4").write_bytes(b"DATA")
        real_copy = snapshot_module.private_copy

        def copy(source: int, target: Path) -> None:
            if target.parent == self.videos:
                raise PermissionError(errno.EACCES, "Permission denied")
            real_copy(source, target)

        store = VideoStore(self.videos, download=False)
        with (
            patch.object(snapshot_module.os, "link", side_effect=OSError(errno.EROFS, "Read-only")),
            patch.object(snapshot_module, "private_copy", copy),
        ):
            path = store.fetch(TASK)
        self.assertEqual((path.read_bytes(), _mode(path)), (b"DATA", 0o600))
        store.release(path)
        self.assertFalse(path.parent.exists())
        self.assertEqual(self.leftovers(), [])


class LinklessDownloadTests(Base):
    def setUp(self) -> None:
        super().setUp()
        (self.videos / "v1.mp4").write_bytes(b"OLD")
        self.enterContext(patch.object(download_module, "urlopen", lambda url, timeout: io.BytesIO(b"NEW")))
        self.enterContext(patch.object(snapshot_module.os, "link", _no_links))
        self.real_copy = shutil.copyfileobj

    def _copy_then(self, action):
        def copy(src, dst, length=0):
            self.real_copy(src, dst, length)
            action()

        return patch.object(snapshot_module.shutil, "copyfileobj", copy)

    def assert_old_and_clean(self) -> None:
        self.assertEqual((self.videos / "v1.mp4").read_bytes(), b"OLD")
        self.assertEqual(self.leftovers(), [])

    def test_cancel_during_the_snapshot_copy_publishes_nothing(self) -> None:
        cancel = threading.Event()
        snapshot = self.videos / ".read-x.mp4"
        with self._copy_then(cancel.set), self.assertRaises(DownloadCancelled):
            download_video(URL, self.videos, "v1.mp4", cancel=cancel, snapshot=snapshot)
        self.assert_old_and_clean()

    def test_deadline_passing_during_the_snapshot_copy_publishes_nothing(self) -> None:
        snapshot = self.videos / ".read-x.mp4"
        with self._copy_then(lambda: time.sleep(0.2)), self.assertRaises(TimeoutError):
            download_video(URL, self.videos, "v1.mp4", deadline_seconds=0.1, snapshot=snapshot)
        self.assert_old_and_clean()

    def test_copied_snapshot_is_private_under_umask_022(self) -> None:
        store = VideoStore(self.videos)
        path = store.fetch(TASK)
        self.assertEqual((path.read_bytes(), _mode(path)), (b"NEW", 0o600))
        self.assertEqual((self.videos / "v1.mp4").read_bytes(), b"NEW")
        store.release(path)
        self.assertEqual(self.leftovers(), [])

    def test_an_existing_file_at_the_snapshot_path_is_never_touched(self) -> None:
        foreign = self.videos / ".read-taken.mp4"
        foreign.write_bytes(b"FOREIGN")
        for link in (_no_links, os.link):
            with self.subTest(link=link.__name__), patch.object(snapshot_module.os, "link", link):
                with self.assertRaises(FileExistsError):
                    download_video(URL, self.videos, "v1.mp4", snapshot=foreign)
                self.assertEqual(foreign.read_bytes(), b"FOREIGN")
                self.assertEqual((self.videos / "v1.mp4").read_bytes(), b"OLD")
                self.assertEqual(sorted(p.name for p in self.videos.glob(".dl-*")), [])


if __name__ == "__main__":
    unittest.main()

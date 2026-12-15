"""Downloads publish atomically and a cancelled worker never overwrites a newer file.

No network: ``urlopen`` is replaced by scripted responses that can block.
"""

import asyncio
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from video_captioning.io import download as download_module
from video_captioning.io.download import DownloadCancelled, download_video
from video_captioning.schemas import VideoTask
from video_captioning.workflow.execution import StageWorkers

URL = "https://videos.example.test/clip.mp4?sig=SECRET"
WAIT = 5.0


class BlockingResponse:
    """Returns ``first`` then blocks the reading thread until ``release`` is set."""

    def __init__(self, first: bytes, rest: bytes) -> None:
        self.chunks = [first, rest]
        self.reading = threading.Event()
        self.release = threading.Event()

    def read(self, _size: int) -> bytes:
        if len(self.chunks) == 1:
            self.reading.set()
            if not self.release.wait(WAIT):
                raise AssertionError("test did not release the download")
        return self.chunks.pop(0) if self.chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class FailingResponse(io.BytesIO):
    def read(self, size: int = -1) -> bytes:
        if self.tell() >= 4:
            raise ConnectionResetError("peer reset")
        return super().read(4)


def _parts(directory: Path) -> list[Path]:
    return sorted(directory.glob(".*.part"))


class DownloadVideoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_success_publishes_complete_file_and_leaves_no_temp(self) -> None:
        with patch.object(download_module, "urlopen", lambda url, timeout: io.BytesIO(b"abc" * 10)):
            path = download_video(URL, videos_dir=self.dir, filename="v1.mp4")
        self.assertEqual(path.read_bytes(), b"abc" * 10)
        self.assertEqual(_parts(self.dir), [])

    def test_failure_keeps_previous_file_and_removes_temp(self) -> None:
        target = self.dir / "v1.mp4"
        target.write_bytes(b"previous")
        with (
            patch.object(download_module, "urlopen", lambda url, timeout: FailingResponse(b"x" * 64)),
            self.assertRaises(ConnectionResetError),
        ):
            download_video(URL, videos_dir=self.dir, filename="v1.mp4")
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(_parts(self.dir), [])

    def test_cancel_event_stops_without_publishing(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with (
            patch.object(download_module, "urlopen", lambda url, timeout: io.BytesIO(b"data")),
            self.assertRaises(DownloadCancelled),
        ):
            download_video(URL, videos_dir=self.dir, filename="v1.mp4", cancel=cancel)
        self.assertFalse((self.dir / "v1.mp4").exists())
        self.assertEqual(_parts(self.dir), [])

    def test_network_timeout_and_total_deadline_are_bounded(self) -> None:
        seen = {}

        def fake_urlopen(url, timeout):
            seen["timeout"] = timeout
            return io.BytesIO(b"y" * (3 * download_module.CHUNK_SIZE))

        with patch.object(download_module, "urlopen", fake_urlopen), self.assertRaises(TimeoutError):
            download_video(URL, videos_dir=self.dir, filename="v1.mp4", deadline_seconds=-1)
        self.assertEqual(seen["timeout"], download_module.SOCKET_TIMEOUT_SECONDS)
        self.assertFalse((self.dir / "v1.mp4").exists())
        self.assertEqual(_parts(self.dir), [])


class CancelledWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = VideoTask(task_id="v1", video_url=URL)

    def _workers(self, slots: int) -> StageWorkers:
        return StageWorkers(asyncio.Semaphore(slots), asyncio.Semaphore(1), None)  # type: ignore[arg-type]

    async def test_cancelled_download_cannot_overwrite_a_retry_of_the_same_file(self) -> None:
        old = BlockingResponse(b"OLD-", b"STALE")
        responses = iter([old, io.BytesIO(b"NEW-COMPLETE")])
        workers = self._workers(slots=2)
        finished: list[threading.Event] = []
        real_download = download_module.download_video

        def tracked_download(*args, **kwargs):
            done = threading.Event()
            finished.append(done)
            try:
                return real_download(*args, **kwargs)
            finally:
                done.set()

        with (
            patch.object(download_module, "urlopen", lambda url, timeout: next(responses)),
            patch.object(download_module, "download_video", tracked_download),
        ):
            first = asyncio.create_task(workers.download(self.task, self.dir, False))
            await asyncio.to_thread(old.reading.wait, WAIT)
            first.cancel()
            await asyncio.sleep(0.05)
            self.assertFalse(first.done())  # still waiting for its thread

            retried = await workers.download(self.task, self.dir, False)
            self.assertEqual(retried.read_bytes(), b"NEW-COMPLETE")

            old.release.set()  # the cancelled thread now finishes its read
            with self.assertRaises(asyncio.CancelledError):
                await first
            # The cancellation propagated only after the cancelled thread ended.
            self.assertTrue(finished[0].is_set())
            for done in finished:  # let any thread a broken version left behind finish
                await asyncio.to_thread(done.wait, WAIT)

        self.assertEqual((self.dir / "v1.mp4").read_bytes(), b"NEW-COMPLETE")
        self.assertEqual(_parts(self.dir), [])
        self.assertEqual(workers.download_slots._value, 2)

    async def test_slot_is_held_until_the_cancelled_thread_finished(self) -> None:
        old = BlockingResponse(b"OLD-", b"STALE")
        responses = iter([old, io.BytesIO(b"NEW")])
        workers = self._workers(slots=1)
        with patch.object(download_module, "urlopen", lambda url, timeout: next(responses)):
            first = asyncio.create_task(workers.download(self.task, self.dir, False))
            await asyncio.to_thread(old.reading.wait, WAIT)
            first.cancel()
            second = asyncio.create_task(workers.download(self.task, self.dir, False))
            await asyncio.sleep(0.05)
            self.assertFalse(second.done())  # the limit of one download still holds
            self.assertFalse((self.dir / "v1.mp4").exists())

            old.release.set()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual((await second).read_bytes(), b"NEW")
        self.assertEqual(_parts(self.dir), [])

    async def test_repeated_cancellation_still_waits_for_the_thread(self) -> None:
        old = BlockingResponse(b"OLD-", b"STALE")
        workers = self._workers(slots=1)
        with patch.object(download_module, "urlopen", lambda url, timeout: old):
            first = asyncio.create_task(workers.download(self.task, self.dir, False))
            await asyncio.to_thread(old.reading.wait, WAIT)
            for _ in range(3):
                first.cancel()
                await asyncio.sleep(0)
            self.assertFalse(first.done())
            old.release.set()
            with self.assertRaises(asyncio.CancelledError):
                await first
        self.assertFalse((self.dir / "v1.mp4").exists())
        self.assertEqual(_parts(self.dir), [])
        self.assertEqual(workers.download_slots._value, 1)


if __name__ == "__main__":
    unittest.main()

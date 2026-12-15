"""Downloads publish atomically and a cancelled worker never overwrites a newer file.

No network: ``urlopen`` is replaced by scripted responses that can block.
"""

import asyncio
import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from video_captioning.pipeline.execution import StageWorkers
from video_captioning.schemas import VideoTask
from video_captioning.storage import VideoStore
from video_captioning.storage import download as download_module
from video_captioning.storage.download import DownloadCancelled, DownloadIncomplete, download_video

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
    """Returns 4 bytes, then the connection resets (through ``read`` and ``read1``)."""

    def read(self, size: int = -1) -> bytes:
        if self.tell() >= 4:
            raise ConnectionResetError("peer reset")
        return super().read(4)

    read1 = read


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


class Response(io.BytesIO):
    """A body with optional headers; ``eof_delay`` stalls the read that reports end of file."""

    def __init__(self, body: bytes, headers: dict | None = None, eof_delay: float = 0.0) -> None:
        super().__init__(body)
        self.headers = headers or {}
        self.eof_delay = eof_delay

    def read1(self, size: int = -1) -> bytes:
        chunk = super().read1(size)
        if not chunk and self.eof_delay:
            time.sleep(self.eof_delay)
        return chunk


class TrickleResponse:
    """Hands out a few bytes per ``read1``; ``read`` would wait to fill a whole chunk."""

    headers: dict = {}

    def __init__(self, body: bytes, step: int) -> None:
        self.body = body
        self.step = step
        self.sizes: list[int] = []

    def read1(self, size: int) -> bytes:
        self.sizes.append(size)
        chunk, self.body = self.body[: self.step], self.body[self.step :]
        return chunk

    def read(self, _size: int) -> bytes:
        raise AssertionError("read() blocks until a whole chunk arrives")

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class DownloadIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.dir / "v1.mp4"
        self.target.write_bytes(b"previous")

    def _download(self, response, **kwargs) -> Path:
        with patch.object(download_module, "urlopen", lambda url, timeout: response):
            return download_video(URL, videos_dir=self.dir, filename="v1.mp4", **kwargs)

    def assert_untouched(self) -> None:
        self.assertEqual(self.target.read_bytes(), b"previous")
        self.assertEqual(_parts(self.dir), [])

    def test_body_shorter_than_content_length_is_not_published(self) -> None:
        with self.assertRaisesRegex(DownloadIncomplete, "ended after 5 of 10 bytes"):
            self._download(Response(b"12345", {"Content-Length": "10"}))
        self.assert_untouched()

    def test_body_longer_than_content_length_is_not_published(self) -> None:
        with self.assertRaisesRegex(DownloadIncomplete, "longer"):
            self._download(Response(b"x" * 12, {"Content-Length": "10"}))
        self.assert_untouched()

    def test_matching_or_unusable_content_length_publishes(self) -> None:
        self.assertEqual(self._download(Response(b"x" * 10, {"Content-Length": "10"})).read_bytes(), b"x" * 10)
        self.assertEqual(self._download(Response(b"yy", {"Content-Length": "abc"})).read_bytes(), b"yy")
        self.assertEqual(_parts(self.dir), [])

    def test_deadline_passing_during_the_end_of_file_read_publishes_nothing(self) -> None:
        with self.assertRaises(TimeoutError):
            self._download(Response(b"data", eof_delay=0.2), deadline_seconds=0.1)
        self.assert_untouched()

    def test_deadline_is_checked_again_right_before_publishing(self) -> None:
        real_fsync = os.fsync

        def slow_fsync(fd: int) -> None:
            real_fsync(fd)
            time.sleep(0.2)

        with patch.object(download_module.os, "fsync", slow_fsync), self.assertRaises(TimeoutError):
            self._download(Response(b"data"), deadline_seconds=0.1)
        self.assert_untouched()

    def test_slow_server_is_read_with_read1_in_bounded_calls(self) -> None:
        body = b"0123456789" * 50
        response = TrickleResponse(body, step=7)
        self.assertEqual(self._download(response).read_bytes(), body)
        self.assertTrue(all(size <= download_module.CHUNK_SIZE for size in response.sizes))
        self.assertEqual(len(response.sizes), len(body) // 7 + 2)

    def test_cancel_during_the_body_removes_the_part_file(self) -> None:
        cancel = threading.Event()

        class CancelAfterFirst(Response):
            def read1(self, size: int = -1) -> bytes:
                cancel.set()
                return super().read1(4)

        with self.assertRaises(DownloadCancelled):
            self._download(CancelAfterFirst(b"x" * 64), cancel=cancel)
        self.assert_untouched()

    def test_cancel_before_the_rename_publishes_nothing(self) -> None:
        cancel = threading.Event()
        real_fsync = os.fsync

        def fsync_then_cancel(fd: int) -> None:
            real_fsync(fd)
            cancel.set()

        with patch.object(download_module.os, "fsync", fsync_then_cancel), self.assertRaises(DownloadCancelled):
            self._download(Response(b"new"), cancel=cancel)
        self.assert_untouched()

    def test_cancel_after_the_rename_keeps_the_complete_file(self) -> None:
        cancel = threading.Event()
        real_replace = os.replace

        def replace_then_cancel(src, dst) -> None:
            real_replace(src, dst)
            cancel.set()

        with patch.object(download_module.os, "replace", replace_then_cancel):
            path = self._download(Response(b"new"), cancel=cancel)
        self.assertEqual(path.read_bytes(), b"new")
        self.assertEqual(_parts(self.dir), [])

    def test_temporary_name_does_not_depend_on_a_long_target_name(self) -> None:
        name = "a" * 251 + ".mp4"  # 255 bytes: the usual NAME_MAX
        with patch.object(download_module, "urlopen", lambda url, timeout: Response(b"long")):
            path = download_video(URL, videos_dir=self.dir, filename=name)
        self.assertEqual((path.name, path.read_bytes()), (name, b"long"))
        self.assertEqual(_parts(self.dir), [])

    def test_longest_task_id_downloads_through_the_video_store(self) -> None:
        task = VideoTask(task_id="t" * 128, video_url=URL)
        store = VideoStore(self.dir)
        with patch.object(download_module, "urlopen", lambda url, timeout: Response(b"ok")):
            path = store.fetch(task)
        self.assertEqual((self.dir / ("t" * 128 + ".mp4")).read_bytes(), b"ok")
        self.assertEqual(path.read_bytes(), b"ok")
        self.assertTrue(path.name.startswith(".read-"))
        store.release(path)
        self.assertFalse(path.exists())
        self.assertEqual(_parts(self.dir), [])


class CancelledWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = VideoTask(task_id="v1", video_url=URL)

    def _workers(self, slots: int) -> StageWorkers:
        return StageWorkers(
            asyncio.Semaphore(slots), asyncio.Semaphore(1), None, VideoStore(self.dir)  # type: ignore[arg-type]
        )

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
            patch("video_captioning.storage.videos.download_video", tracked_download),
        ):
            first = asyncio.create_task(workers.download(self.task))
            await asyncio.to_thread(old.reading.wait, WAIT)
            first.cancel()
            await asyncio.sleep(0.05)
            self.assertFalse(first.done())  # still waiting for its thread

            retried = await workers.download(self.task)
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
            first = asyncio.create_task(workers.download(self.task))
            await asyncio.to_thread(old.reading.wait, WAIT)
            first.cancel()
            second = asyncio.create_task(workers.download(self.task))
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
            first = asyncio.create_task(workers.download(self.task))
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

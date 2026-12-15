"""Bounded execution of the shared stages and structured cancellation helpers."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import structlog

from video_captioning.config import ConcurrencyConfig
from video_captioning.pipeline.contracts import PreprocessFn, VideoSource
from video_captioning.preprocessing import PreprocessedVideo, PreprocessingConfig, process_video
from video_captioning.schemas import VideoTask


log = structlog.get_logger(__name__)


@dataclass
class StageWorkers:
    """Shared limits of one run: download threads, the CPU process pool and model slots."""

    download_slots: asyncio.Semaphore
    inference_slots: asyncio.Semaphore
    process_pool: ProcessPoolExecutor
    videos: VideoSource
    preprocess_fn: PreprocessFn = process_video

    async def download(self, task: VideoTask) -> Path:
        """Fetch the video in a thread, holding a download slot.

        A thread cannot be interrupted, so on cancellation the fetch is told to
        stop (``cancel`` is set; the storage layer checks it between reads and
        before publishing) and the slot is kept until the thread has really
        finished; a path it still returned is released. Then
        ``CancelledError`` propagates.
        """
        async with self.download_slots:
            cancel = threading.Event()
            worker = asyncio.ensure_future(asyncio.to_thread(self.videos.fetch, task, cancel))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancel.set()
                try:
                    await wait_until_done(worker)
                finally:
                    if not worker.cancelled() and worker.exception() is None:
                        self.release(worker.result())
                raise

    async def preprocess(
        self, task_id: str, video_path: Path, config: PreprocessingConfig
    ) -> PreprocessedVideo:
        """Run the CPU-bound preprocessing in the process pool.

        A job that already runs cannot be stopped, so on cancellation it is
        awaited (a queued one is withdrawn) before ``CancelledError``
        propagates: the caller may release the video file only afterwards.
        """
        job = self.process_pool.submit(partial(self.preprocess_fn, video_path, config, task_id=task_id))
        result = asyncio.wrap_future(job)
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            if not result.done():
                job.cancel()
                await wait_until_done(result)
            raise

    def release(self, video_path: Path) -> None:
        """Hand a fetched path back to the source (e.g. remove a private copy)."""
        release = getattr(self.videos, "release", None)
        if release is None:
            return
        try:
            release(video_path)
        except OSError as error:
            log.warning("video_release_failed", error=type(error).__name__)


async def wait_until_done(future: asyncio.Future) -> None:
    """Wait until ``future`` has finished, even if the caller is cancelled
    (any number of times) meanwhile; then re-raise that cancellation.

    The outcome of ``future`` is marked as retrieved but not raised: callers
    read it themselves when they need it.

    A cancellation of the caller is told apart from one of ``future`` by the
    caller task's pending cancellation count (``Task.cancelling()``), not by
    whether ``future`` is still running: a request that arrives in the same
    loop turn in which ``future`` finishes is still re-raised. A cancelled
    ``future`` alone just ends the wait.
    """
    task = asyncio.current_task()
    requests_before = task.cancelling() if task is not None else 0
    deferred: asyncio.CancelledError | None = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as error:
            if task is not None and task.cancelling() > requests_before:
                deferred = error
        except Exception:
            pass
    if not future.cancelled():
        future.exception()  # mark as retrieved
    if task is not None and task.cancelling() > requests_before:
        raise deferred or asyncio.CancelledError()


async def gather_or_cancel[Result](awaitables: Iterable[Awaitable[Result]]) -> list[Result]:
    """Like ``asyncio.gather``, but no child outlives the call.

    If any child fails or is cancelled (also when it cancels itself), the others
    are cancelled and awaited before that outcome is re-raised; a cancelled
    child re-raises ``CancelledError``. If the caller is cancelled, all children
    are cancelled and awaited first. If iterating ``awaitables`` raises, the
    children started so far are cancelled and awaited and the error propagates
    (coroutines the iterator had not yielded yet are not started). Results keep
    the input order. Callers that want partial results convert ordinary errors
    inside their children.

    Completions are consumed from a queue fed by done-callbacks, so the cost is
    linear in the number of children.
    """
    tasks: list[asyncio.Future[Result]] = []
    failed: asyncio.Future[Result] | None = None
    try:
        for awaitable in awaitables:
            tasks.append(asyncio.ensure_future(awaitable))
        completed: asyncio.Queue[asyncio.Future[Result]] = asyncio.Queue()
        for task in tasks:
            task.add_done_callback(completed.put_nowait)
        for _ in range(len(tasks)):
            task = await completed.get()
            if task.cancelled() or task.exception() is not None:
                failed = task
                break
    finally:
        await _cancel_and_wait(tasks)
    if failed is not None:
        if failed.cancelled():
            raise asyncio.CancelledError()
        raise failed.exception()  # type: ignore[misc]
    return [task.result() for task in tasks]


async def _cancel_and_wait(tasks: list[asyncio.Future]) -> None:
    """Cancel unfinished ``tasks`` and wait until every one has finished.

    A cancellation of the caller while waiting is deferred until then, so the
    resources the children use (clients, pools) are never released under them.
    """
    pending = {task for task in tasks if not task.done()}
    for task in pending:
        task.cancel()
    deferred: asyncio.CancelledError | None = None
    while pending:
        try:
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            deferred = error
            pending = {task for task in pending if not task.done()}
    for task in tasks:  # mark outcomes as retrieved; they are reported by the caller
        if not task.cancelled():
            task.exception()
    if deferred is not None:
        raise deferred


async def run_ordered_tasks[Result](
    tasks: list[VideoTask],
    config: ConcurrencyConfig,
    run_one: Callable[[VideoTask, StageWorkers], Awaitable[Result]],
    on_error: Callable[[VideoTask, Exception], Result] | None = None,
    *,
    videos: VideoSource,
    preprocess_fn: PreprocessFn = process_video,
) -> list[Result]:
    """Run ``run_one`` for every task concurrently under shared stage limits.

    Results keep the input order. At most ``config.max_in_flight_tasks`` calls
    of ``run_one`` run at once (in input order). An ordinary exception of one
    task becomes its result through ``on_error`` (re-raised without it);
    cancellation is never converted. The process pool is shut down only after
    every task has finished, in a thread so the event loop keeps running, and
    the call returns (or propagates a cancellation) only once it is shut down.
    """
    if not tasks:
        return []

    download_slots = asyncio.Semaphore(config.max_download_workers)
    inference_slots = asyncio.Semaphore(config.max_inference_workers)
    task_slots = asyncio.Semaphore(config.max_in_flight_tasks or len(tasks))
    pool = ProcessPoolExecutor(max_workers=config.preprocess_workers(len(tasks)))
    try:
        workers = StageWorkers(download_slots, inference_slots, pool, videos, preprocess_fn)

        async def run_with_fallback(task: VideoTask) -> Result:
            try:
                async with task_slots:
                    return await run_one(task, workers)
            except Exception as error:
                if on_error is None:
                    raise
                return on_error(task, error)

        return await gather_or_cancel(run_with_fallback(task) for task in tasks)
    finally:
        shutdown = asyncio.ensure_future(asyncio.to_thread(pool.shutdown, wait=True))
        await wait_until_done(shutdown)

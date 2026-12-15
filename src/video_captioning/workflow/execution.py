"""Bounded execution of the shared download and preprocessing stages."""

import asyncio
import os
import threading
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from video_captioning.io.download import resolve_video_path
from video_captioning.preprocessing import PreprocessedVideo, PreprocessingConfig, process_video
from video_captioning.schemas import VideoTask


class ConcurrencyConfig(BaseModel):
    """Stage limits; ``max_preprocess_workers=None`` uses min(tasks, CPU count)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_download_workers: int = Field(2, ge=1)
    max_preprocess_workers: int | None = Field(None, ge=1)
    max_inference_workers: int = Field(3, ge=1)

    def preprocess_workers(self, num_tasks: int) -> int:
        return self.max_preprocess_workers or min(num_tasks, os.cpu_count() or 2)


@dataclass
class StageWorkers:
    download_slots: asyncio.Semaphore
    inference_slots: asyncio.Semaphore
    process_pool: ProcessPoolExecutor

    async def download(self, task: VideoTask, videos_dir: Path, skip_download: bool) -> Path:
        """Resolve or download the video in a thread, holding a download slot.

        A thread cannot be interrupted, so on cancellation the download is told
        to stop (it checks between chunks and before publishing the file) and
        the slot is kept until the thread has really finished; then
        ``CancelledError`` propagates. The cancelled download publishes nothing.
        """
        async with self.download_slots:
            cancel = threading.Event()
            worker = asyncio.ensure_future(
                asyncio.to_thread(resolve_video_path, task, videos_dir, skip_download, cancel=cancel)
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancel.set()
                await _wait_for_thread(worker)
                raise

    async def preprocess(
        self, task_id: str, video_path: Path, config: PreprocessingConfig
    ) -> PreprocessedVideo:
        return await asyncio.get_running_loop().run_in_executor(
            self.process_pool, partial(process_video, video_path, config, task_id=task_id)
        )


async def _wait_for_thread(worker: asyncio.Future) -> None:
    """Wait until ``worker`` has finished, deferring further cancellations of
    the caller; its outcome is discarded (the caller is being cancelled)."""
    deferred: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as error:
            if worker.done():
                break
            deferred = error
        except Exception:
            break
    if not worker.cancelled():
        worker.exception()  # mark as retrieved
    if deferred is not None:
        raise deferred


async def gather_or_cancel[Result](awaitables: Iterable[Awaitable[Result]]) -> list[Result]:
    """Like ``asyncio.gather``, but no child outlives the call.

    If any child fails or is cancelled (also when it cancels itself), the others
    are cancelled and awaited before that outcome is re-raised; a cancelled
    child re-raises ``CancelledError``. If the caller is cancelled, all children
    are cancelled and awaited first. Results keep the input order. Callers that
    want partial results convert ordinary errors inside their children.
    """
    tasks = [asyncio.ensure_future(awaitable) for awaitable in awaitables]
    failed: asyncio.Future[Result] | None = None
    try:
        pending: set[asyncio.Future[Result]] = set(tasks)
        while pending and failed is None:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            failed = next((task for task in tasks if task in done and _failed(task)), None)
    finally:
        await _cancel_and_wait(tasks)
    if failed is not None:
        if failed.cancelled():
            raise asyncio.CancelledError()
        raise failed.exception()  # type: ignore[misc]
    return [task.result() for task in tasks]


def _failed(task: asyncio.Future) -> bool:
    return task.cancelled() or task.exception() is not None


async def _cancel_and_wait(tasks: list[asyncio.Future]) -> None:
    """Cancel unfinished ``tasks`` and wait until every one has finished.

    A cancellation of the caller while waiting is deferred until then, so the
    resources the children use (clients, pools) are never released under them.
    """
    for task in tasks:
        if not task.done():
            task.cancel()
    deferred: asyncio.CancelledError | None = None
    while pending := [task for task in tasks if not task.done()]:
        try:
            await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            deferred = error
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
) -> list[Result]:
    if not tasks:
        return []

    download_slots = asyncio.Semaphore(config.max_download_workers)
    inference_slots = asyncio.Semaphore(config.max_inference_workers)
    with ProcessPoolExecutor(max_workers=config.preprocess_workers(len(tasks))) as pool:
        workers = StageWorkers(download_slots, inference_slots, pool)

        async def run_with_fallback(task: VideoTask) -> Result:
            try:
                return await run_one(task, workers)
            except Exception as error:
                if on_error is None:
                    raise
                return on_error(task, error)

        return await gather_or_cancel(run_with_fallback(task) for task in tasks)

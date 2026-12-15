"""Bounded execution of the shared download and preprocessing stages."""

import asyncio
import os
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from video_captioning.io.download import resolve_video_path
from video_captioning.preprocessing.api import preprocess
from video_captioning.preprocessing.options import PreprocessOptions
from video_captioning.preprocessing.types import PreprocessedVideo
from video_captioning.schemas import VideoTask


class ConcurrencyConfig(BaseModel):
    """Stage limits; ``max_preprocess_workers=None`` uses min(tasks, CPU count)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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
        async with self.download_slots:
            return await asyncio.to_thread(resolve_video_path, task, videos_dir, skip_download)

    async def preprocess(
        self, task_id: str, video_path: Path, options: PreprocessOptions
    ) -> PreprocessedVideo:
        return await asyncio.get_running_loop().run_in_executor(
            self.process_pool, partial(preprocess, task_id, video_path, options=options)
        )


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

        return await asyncio.gather(*(run_with_fallback(task) for task in tasks))

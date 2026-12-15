"""Concurrent video analysis and styled caption generation."""

import asyncio
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import structlog

from video_captioning.io.input import VideoTask
from video_captioning.models.caption_generation import async_generate_caption
from video_captioning.models.client import AsyncModelClient
from video_captioning.models.prompts import Prompt
from video_captioning.models.response_parsing import parse_json_from_model_response
from video_captioning.models.types import ModelRequestError
from video_captioning.preprocessing.options import PreprocessOptions
from video_captioning.workflow.execution import ConcurrencyConfig, StageWorkers, run_ordered_tasks

log = structlog.get_logger(__name__)


class CaptionResult(TypedDict):
    task_id: str
    captions: dict[str, str]


class CaptionParams(TypedDict, total=False):
    temperature: float | None
    max_tokens: int | None
    timeout_seconds: float | None


async def run_workflow_task(
    task: VideoTask,
    *,
    vlm_client: AsyncModelClient,
    caption_clients: dict[str, AsyncModelClient],
    caption_params_for_style: Callable[[str], CaptionParams],
    analysis_prompt: Prompt,
    videos_dir: Path,
    styles: list[str],
    workers: StageWorkers,
    options: PreprocessOptions,
    skip_download: bool = False,
) -> CaptionResult:
    task_id = task["task_id"]
    t0 = time.perf_counter()

    video_path = await workers.download(task, videos_dir, skip_download)
    t1 = time.perf_counter()

    preprocessed = await workers.preprocess(task_id, video_path, options)
    t2 = time.perf_counter()

    async with workers.inference_slots:
        if preprocessed.upload_mode == "frames":
            vlm_response = await vlm_client.generate_from_individual_frames(
                preprocessed.frames_b64,
                analysis_prompt.system,
                analysis_prompt.user,
                frame_timestamps=preprocessed.frame_timestamps,
            )
        else:
            vlm_response = await vlm_client.generate_from_frame_grids(
                preprocessed.grids_b64,
                analysis_prompt.system,
                analysis_prompt.user,
                grids_meta=preprocessed.grids_meta,
            )
    analysis = parse_json_from_model_response(vlm_response)
    t3 = time.perf_counter()

    async def _caption(style: str) -> tuple[str, str]:
        client = caption_clients.get(style)
        if client is None:
            raise ModelRequestError(f"No caption client configured for style '{style}'")
        params = caption_params_for_style(style)
        async with workers.inference_slots:
            text = await async_generate_caption(
                client,
                analysis,
                style,
                temperature=params.get("temperature"),
                max_tokens=params.get("max_tokens"),
                timeout_seconds=params.get("timeout_seconds"),
            )
        return style, text

    caption_pairs = await asyncio.gather(*[_caption(style) for style in styles])
    captions = dict(caption_pairs)
    t4 = time.perf_counter()

    key_seconds = sorted(round(t, 1) for t in preprocessed.frame_timestamps)

    log.info(
        "workflow_task_complete",
        task_id=task_id,
        resolve_video_s=round(t1 - t0, 4),
        preprocess_s=round(t2 - t1, 4),
        vlm_s=round(t3 - t2, 4),
        captions_s=round(t4 - t3, 4),
        total_s=round(t4 - t0, 4),
        key_seconds=key_seconds,
        key_frame_count=len(key_seconds),
    )

    return {"task_id": task_id, "captions": captions}


async def run_workflow_tasks(
    tasks: list[VideoTask],
    *,
    vlm_client: AsyncModelClient,
    caption_clients: dict[str, AsyncModelClient],
    caption_params_for_style: Callable[[str], CaptionParams],
    analysis_prompt: Prompt,
    videos_dir: Path,
    styles_resolver: Callable[[VideoTask], list[str]],
    config: ConcurrencyConfig = ConcurrencyConfig(),
    options: PreprocessOptions = PreprocessOptions(strategy="smart", max_frames=32),
    skip_download: bool = False,
    on_error: Callable[[VideoTask, Exception], CaptionResult] | None = None,
) -> list[CaptionResult]:
    async def run_one(task: VideoTask, workers: StageWorkers) -> CaptionResult:
        return await run_workflow_task(
            task,
            vlm_client=vlm_client,
            caption_clients=caption_clients,
            caption_params_for_style=caption_params_for_style,
            analysis_prompt=analysis_prompt,
            videos_dir=videos_dir,
            styles=styles_resolver(task),
            workers=workers,
            options=options,
            skip_download=skip_download,
        )

    return await run_ordered_tasks(tasks, config, run_one, on_error)

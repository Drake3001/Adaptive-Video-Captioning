"""Concurrent video analysis and styled caption generation."""

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import structlog

from video_captioning.models.caption_generation import async_generate_caption
from video_captioning.models.client import AsyncModelClient
from video_captioning.models.prompts import Prompt
from video_captioning.models.response_parsing import parse_json_from_model_response
from video_captioning.preprocessing import PreprocessingConfig
from video_captioning.schemas import CaptionResult, VideoResult, VideoTask, validate_analysis
from video_captioning.workflow.errors import public_error
from video_captioning.workflow.execution import ConcurrencyConfig, StageWorkers, run_ordered_tasks

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class CaptionParams:
    """Generation overrides for one caption style; ``None`` keeps the client default."""

    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None


def unsupported_styles_result(task_id: str, styles: Sequence[str]) -> VideoResult:
    """``failed`` result for a task none of whose styles has a caption client."""
    return VideoResult.failure(
        task_id, f"No caption client configured for styles: {', '.join(styles)}", styles
    )


async def run_workflow_task(
    task: VideoTask,
    *,
    vlm_client: AsyncModelClient,
    caption_clients: Mapping[str, AsyncModelClient],
    caption_params_for_style: Callable[[str], CaptionParams],
    analysis_prompt: Prompt,
    videos_dir: Path,
    styles: Sequence[str],
    workers: StageWorkers,
    preprocessing: PreprocessingConfig,
    skip_download: bool = False,
) -> VideoResult:
    """Analyse one video and caption it in every requested style.

    Styles without a configured client fail individually, before any download or
    model call. A failing caption request only fails its own style.
    """
    task_id = task.task_id
    unknown = {style for style in styles if style not in caption_clients}
    if len(unknown) == len(styles):
        return unsupported_styles_result(task_id, styles)

    t0 = time.perf_counter()
    video_path = await workers.download(task, videos_dir, skip_download)
    t1 = time.perf_counter()

    preprocessed = await workers.preprocess(task_id, video_path, preprocessing)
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
    analysis = validate_analysis(analysis_prompt.name, parse_json_from_model_response(vlm_response))
    analysis_json = analysis.model_dump(mode="json")
    t3 = time.perf_counter()

    async def _caption(style: str) -> CaptionResult:
        if style in unknown:
            return CaptionResult(style=style, error=f"No caption client configured for style '{style}'")
        params = caption_params_for_style(style)
        try:
            async with workers.inference_slots:
                text = await async_generate_caption(
                    caption_clients[style],
                    analysis_json,
                    style,
                    temperature=params.temperature,
                    max_tokens=params.max_tokens,
                    timeout_seconds=params.timeout_seconds,
                )
        except Exception as error:
            log.error("caption_failed", task_id=task_id, style=style, error=public_error(error))
            return CaptionResult(style=style, error=public_error(error))
        if not text.strip():
            log.error("caption_failed", task_id=task_id, style=style, error="EmptyCaption")
            return CaptionResult(style=style, error="EmptyCaption: model returned no text")
        return CaptionResult(style=style, text=text)

    captions = await asyncio.gather(*(_caption(style) for style in styles))
    t4 = time.perf_counter()

    result = VideoResult.from_captions(task_id, captions)
    key_seconds = sorted(round(t, 1) for t in preprocessed.frame_timestamps)
    log.info(
        "workflow_task_complete",
        task_id=task_id,
        status=result.status,
        resolve_video_s=round(t1 - t0, 4),
        preprocess_s=round(t2 - t1, 4),
        vlm_s=round(t3 - t2, 4),
        captions_s=round(t4 - t3, 4),
        total_s=round(t4 - t0, 4),
        key_seconds=key_seconds,
        key_frame_count=len(key_seconds),
    )
    return result


async def run_workflow_tasks(
    tasks: Sequence[VideoTask],
    *,
    vlm_client: AsyncModelClient,
    caption_clients: Mapping[str, AsyncModelClient],
    caption_params_for_style: Callable[[str], CaptionParams],
    analysis_prompt: Prompt,
    videos_dir: Path,
    styles_resolver: Callable[[VideoTask], list[str]],
    config: ConcurrencyConfig = ConcurrencyConfig(),
    preprocessing: PreprocessingConfig = PreprocessingConfig(),
    skip_download: bool = False,
    on_error: Callable[[VideoTask, Exception], VideoResult] | None = None,
) -> list[VideoResult]:
    """Run all tasks concurrently; results keep the input order.

    A task-level exception is turned into a result by ``on_error`` (by default a
    ``failed`` result for every resolved style), so one task cannot abort the batch.
    """

    def default_on_error(task: VideoTask, error: Exception) -> VideoResult:
        message = public_error(error)
        log.error("workflow_task_failed", task_id=task.task_id, error=message)
        return VideoResult.failure(task.task_id, message, styles_resolver(task))

    async def run_one(task: VideoTask, workers: StageWorkers) -> VideoResult:
        return await run_workflow_task(
            task,
            vlm_client=vlm_client,
            caption_clients=caption_clients,
            caption_params_for_style=caption_params_for_style,
            analysis_prompt=analysis_prompt,
            videos_dir=videos_dir,
            styles=styles_resolver(task),
            workers=workers,
            preprocessing=preprocessing,
            skip_download=skip_download,
        )

    return await run_ordered_tasks(list(tasks), config, run_one, on_error or default_on_error)

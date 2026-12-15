"""Concurrent video analysis and styled caption generation."""

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import structlog

from video_captioning.preprocessing import PreprocessingConfig
from video_captioning.schemas import CaptionResult, VideoResult, VideoTask
from video_captioning.workflow.contracts import Analyzer, CaptionWriter
from video_captioning.workflow.errors import public_error
from video_captioning.workflow.execution import (
    ConcurrencyConfig,
    StageWorkers,
    gather_or_cancel,
    run_ordered_tasks,
)

log = structlog.get_logger(__name__)


def _no_client(style: str) -> str:
    return f"No caption client configured for style '{style}'"


def unsupported_styles_result(
    task_id: str, styles: Sequence[str], reasons: Mapping[str, str] | None = None
) -> VideoResult:
    """``failed`` result for a task none of whose styles has a caption client.

    ``reasons`` gives a safe per-style explanation (e.g. a configuration error of
    that style's client); styles without one get the generic message.
    """
    reasons = reasons or {}
    if not any(style in reasons for style in styles):
        return VideoResult.failure(
            task_id, f"No caption client configured for styles: {', '.join(styles)}", styles
        )
    return VideoResult(
        task_id=task_id,
        status="failed",
        captions=[
            CaptionResult(style=style, error=reasons.get(style) or _no_client(style))
            for style in styles
        ],
        error=f"No caption client available for styles: {', '.join(styles)}",
    )


async def run_workflow_task(
    task: VideoTask,
    *,
    analyzer: Analyzer,
    captioner: CaptionWriter,
    videos_dir: Path,
    styles: Sequence[str],
    workers: StageWorkers,
    preprocessing: PreprocessingConfig,
    skip_download: bool = False,
    unavailable_styles: Mapping[str, str] | None = None,
) -> VideoResult:
    """Analyse one video and caption it in every requested style.

    Styles the captioner does not support, or listed in ``unavailable_styles``
    (style -> safe reason), fail individually; if no style is left the task
    fails before any download or model call. A failing caption request only
    fails its own style. Every model call holds an inference slot. If a caption
    request is cancelled, the other ones are cancelled and awaited before the
    cancellation propagates.
    """
    task_id = task.task_id
    unavailable = unavailable_styles or {}
    unknown = {
        style: unavailable.get(style) or _no_client(style)
        for style in styles
        if style in unavailable or not captioner.supports(style)
    }
    if len(unknown) == len(styles):
        return unsupported_styles_result(task_id, styles, unavailable)

    t0 = time.perf_counter()
    video_path = await workers.download(task, videos_dir, skip_download)
    t1 = time.perf_counter()

    preprocessed = await workers.preprocess(task_id, video_path, preprocessing)
    t2 = time.perf_counter()

    async with workers.inference_slots:
        analysis = await analyzer.analyze(preprocessed)
    t3 = time.perf_counter()

    async def _caption(style: str) -> CaptionResult:
        if style in unknown:
            return CaptionResult(style=style, error=unknown[style])
        try:
            async with workers.inference_slots:
                text = await captioner.caption(analysis, style)
        except Exception as error:
            log.error("caption_failed", task_id=task_id, style=style, error=public_error(error))
            return CaptionResult(style=style, error=public_error(error))
        if not text.strip():
            log.error("caption_failed", task_id=task_id, style=style, error="EmptyCaption")
            return CaptionResult(style=style, error="EmptyCaption: model returned no text")
        return CaptionResult(style=style, text=text)

    captions = await gather_or_cancel(_caption(style) for style in styles)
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
    analyzer: Analyzer,
    captioner: CaptionWriter,
    videos_dir: Path,
    styles_resolver: Callable[[VideoTask], list[str]],
    config: ConcurrencyConfig = ConcurrencyConfig(),
    preprocessing: PreprocessingConfig = PreprocessingConfig(),
    skip_download: bool = False,
    on_error: Callable[[VideoTask, Exception], VideoResult] | None = None,
    unavailable_styles: Mapping[str, str] | None = None,
) -> list[VideoResult]:
    """Run all tasks concurrently; results keep the input order.

    A task-level exception is turned into a result by ``on_error`` (by default a
    ``failed`` result for every resolved style), so one task cannot abort the batch.
    A cancellation is not an error: every task is cancelled and awaited, then it
    propagates. ``unavailable_styles`` is passed to :func:`run_workflow_task`.
    """

    def default_on_error(task: VideoTask, error: Exception) -> VideoResult:
        message = public_error(error)
        log.error("workflow_task_failed", task_id=task.task_id, error=message)
        return VideoResult.failure(task.task_id, message, styles_resolver(task))

    async def run_one(task: VideoTask, workers: StageWorkers) -> VideoResult:
        return await run_workflow_task(
            task,
            analyzer=analyzer,
            captioner=captioner,
            videos_dir=videos_dir,
            styles=styles_resolver(task),
            workers=workers,
            preprocessing=preprocessing,
            skip_download=skip_download,
            unavailable_styles=unavailable_styles,
        )

    return await run_ordered_tasks(list(tasks), config, run_one, on_error or default_on_error)

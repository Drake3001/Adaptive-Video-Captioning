"""Stage orchestration: fetch → preprocess → analyse → caption every style."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

import structlog

from video_captioning.config import ConcurrencyConfig
from video_captioning.pipeline.contracts import (
    Analyzer,
    CaptionWriter,
    PreprocessFn,
    VideoSource,
)
from video_captioning.pipeline.errors import public_error
from video_captioning.pipeline.execution import StageWorkers, gather_or_cancel, run_ordered_tasks
from video_captioning.pipeline.metrics import (
    PreprocessMetrics,
    PreprocessOutcome,
    Stage,
    TaskMetrics,
    TaskOutcome,
)
from video_captioning.preprocessing import PreprocessedVideo, PreprocessingConfig, process_video
from video_captioning.schemas import ALL_STYLES_FAILED, CaptionResult, VideoResult, VideoTask

log = structlog.get_logger(__name__)


class StageError(Exception):
    """An ordinary exception of one stage, tagged with that stage (internal)."""

    def __init__(self, stage: Stage, error: Exception) -> None:
        super().__init__(stage)
        self.stage = stage
        self.error = error


async def _in_stage[T](stage: Stage, awaitable: Awaitable[T]) -> T:
    try:
        return await awaitable
    except Exception as error:
        raise StageError(stage, error) from error


def _unwrap(error: Exception) -> tuple[Stage | None, Exception]:
    if isinstance(error, StageError):
        return error.stage, error.error
    return None, error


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


@dataclass
class _Prepared:
    video: PreprocessedVideo
    started: float
    fetch_s: float
    preprocess_s: float

    def metrics_fields(self, finished: float) -> dict:
        video = self.video
        return {
            "fetch_s": round(self.fetch_s, 4),
            "preprocess_s": round(self.preprocess_s, 4),
            "total_s": round(finished - self.started, 4),
            "video": video.metadata,
            "upload_mode": video.upload_mode,
            "sampled_count": video.sampled_count,
            "post_pruned_count": video.post_pruned_count,
            "image_count": len(video.frames_b64) or len(video.grids),
            "frame_timestamps": list(video.frame_timestamps),
        }


async def _fetch_and_preprocess(
    task: VideoTask, workers: StageWorkers, preprocessing: PreprocessingConfig
) -> _Prepared:
    t0 = time.perf_counter()
    video_path = await _in_stage("fetch", workers.download(task))
    t1 = time.perf_counter()
    try:
        video = await _in_stage(
            "preprocess", workers.preprocess(task.task_id, video_path, preprocessing)
        )
    finally:
        # Only after the preprocessing job has ended, also on cancellation.
        workers.release(video_path)
    t2 = time.perf_counter()
    return _Prepared(video, t0, t1 - t0, t2 - t1)


async def run_video_task(
    task: VideoTask,
    *,
    analyzer: Analyzer,
    captioner: CaptionWriter,
    styles: Sequence[str],
    workers: StageWorkers,
    preprocessing: PreprocessingConfig,
    unavailable_styles: Mapping[str, str] | None = None,
) -> TaskOutcome:
    """Fetch, preprocess and analyse one video, then caption it in every style.

    Styles the captioner does not support, or listed in ``unavailable_styles``
    (style -> safe reason), fail individually; if no style is left the task
    fails before any download or model call. A failing caption request only
    fails its own style. Every model call holds an inference slot. If a caption
    request is cancelled, the other ones are cancelled and awaited before the
    cancellation propagates. A stage error propagates as :class:`StageError`.
    """
    task_id = task.task_id
    unavailable = unavailable_styles or {}
    unknown = {
        style: unavailable.get(style) or _no_client(style)
        for style in styles
        if style in unavailable or not captioner.supports(style)
    }
    if len(unknown) == len(styles):
        return TaskOutcome(
            result=unsupported_styles_result(task_id, styles, unavailable), failed_stage="captions"
        )

    prepared = await _fetch_and_preprocess(task, workers, preprocessing)

    t2 = time.perf_counter()
    async with workers.inference_slots:
        analysis = await _in_stage("analysis", analyzer.analyze(prepared.video))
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
    metrics = TaskMetrics(
        **prepared.metrics_fields(t4), analysis_s=round(t3 - t2, 4), captions_s=round(t4 - t3, 4)
    )
    log.info(
        "pipeline_task_complete",
        task_id=task_id,
        status=result.status,
        fetch_s=metrics.fetch_s,
        preprocess_s=metrics.preprocess_s,
        vlm_s=metrics.analysis_s,
        captions_s=metrics.captions_s,
        total_s=metrics.total_s,
        key_frame_count=len(metrics.frame_timestamps),
    )
    failed_stage: Stage | None = "captions" if result.error == ALL_STYLES_FAILED else None
    return TaskOutcome(result=result, metrics=metrics, failed_stage=failed_stage)


async def run_video_tasks(
    tasks: Sequence[VideoTask],
    *,
    analyzer: Analyzer,
    captioner: CaptionWriter,
    videos: VideoSource,
    styles_resolver: Callable[[VideoTask], list[str]],
    config: ConcurrencyConfig = ConcurrencyConfig(),
    preprocessing: PreprocessingConfig = PreprocessingConfig(),
    preprocess_fn: PreprocessFn = process_video,
    unavailable_styles: Mapping[str, str] | None = None,
) -> list[TaskOutcome]:
    """Run all tasks concurrently; outcomes keep the input order.

    A task-level exception becomes a ``failed`` result for every resolved style
    (with the stage it came from), so one task cannot abort the batch. A
    cancellation is not an error: every task is cancelled and awaited, then it
    propagates.
    """

    def on_error(task: VideoTask, error: Exception) -> TaskOutcome:
        stage, error = _unwrap(error)
        message = public_error(error)
        log.error("pipeline_task_failed", task_id=task.task_id, stage=stage, error=message)
        return TaskOutcome(
            result=VideoResult.failure(task.task_id, message, styles_resolver(task)),
            failed_stage=stage,
        )

    async def run_one(task: VideoTask, workers: StageWorkers) -> TaskOutcome:
        return await run_video_task(
            task,
            analyzer=analyzer,
            captioner=captioner,
            styles=styles_resolver(task),
            workers=workers,
            preprocessing=preprocessing,
            unavailable_styles=unavailable_styles,
        )

    return await run_ordered_tasks(
        list(tasks), config, run_one, on_error, videos=videos, preprocess_fn=preprocess_fn
    )


async def preprocess_video_tasks(
    tasks: Sequence[VideoTask],
    *,
    videos: VideoSource,
    config: ConcurrencyConfig = ConcurrencyConfig(),
    preprocessing: PreprocessingConfig = PreprocessingConfig(),
    preprocess_fn: PreprocessFn = process_video,
) -> list[PreprocessOutcome]:
    """Fetch and preprocess every task (no model calls); outcomes keep the input order.

    Uses the same stage workers and limits as :func:`run_video_tasks`; the
    encoded images are dropped once the metrics are taken.
    """

    def on_error(task: VideoTask, error: Exception) -> PreprocessOutcome:
        stage, error = _unwrap(error)
        message = public_error(error)
        log.error("preprocess_task_failed", task_id=task.task_id, stage=stage, error=message)
        return PreprocessOutcome(
            task_id=task.task_id, status="failed", error=message, failed_stage=stage or "preprocess"
        )

    async def run_one(task: VideoTask, workers: StageWorkers) -> PreprocessOutcome:
        prepared = await _fetch_and_preprocess(task, workers, preprocessing)
        metrics = PreprocessMetrics(**prepared.metrics_fields(time.perf_counter()))
        return PreprocessOutcome(task_id=task.task_id, status="ok", metrics=metrics)

    return await run_ordered_tasks(
        list(tasks), config, run_one, on_error, videos=videos, preprocess_fn=preprocess_fn
    )

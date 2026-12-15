"""Bind the validated application settings to the caption workflow."""

from collections.abc import Callable, Sequence
from pathlib import Path

from video_captioning.config import ModelStageConfig, PipelineConfig
from video_captioning.models.api import create_async_model_client
from video_captioning.models.caption_generation import list_caption_styles
from video_captioning.models.client import AsyncModelClient
from video_captioning.models.prompts import Prompt, load_prompt
from video_captioning.schemas import InvalidTask, VideoResult, VideoTask
from video_captioning.workflow.async_pipeline import (
    CaptionParams,
    run_workflow_tasks,
    unsupported_styles_result,
)

FRAME_PROMPT_MAP = {
    "detailed_chronological": "detailed_chronological_frames",
}


def _make_styles_resolver(cfg: PipelineConfig) -> Callable[[VideoTask], list[str]]:
    default_styles = cfg.inference.captions.configured_styles() or list_caption_styles()

    def _resolve_styles(task: VideoTask) -> list[str]:
        return list(task.styles) if task.styles is not None else list(default_styles)

    return _resolve_styles


def _caption_params_for_style(cfg: PipelineConfig, style: str) -> CaptionParams:
    model_cfg = cfg.inference.captions.model_for_style(style)
    return CaptionParams(
        temperature=model_cfg.temperature,
        max_tokens=model_cfg.max_tokens,
        timeout_seconds=model_cfg.timeout_seconds,
    )


def _needed_styles(
    tasks: Sequence[VideoTask], resolve_styles: Callable[[VideoTask], list[str]]
) -> list[str]:
    """Known styles that the given tasks actually request, in first-seen order.

    Unknown names are left out: they fail per style without a client, so they
    must not force credentials for a provider nobody uses.
    """
    known = set(list_caption_styles())
    needed: dict[str, None] = {}
    for task in tasks:
        needed.update((style, None) for style in resolve_styles(task) if style in known)
    return list(needed)


def _build_caption_clients(
    cfg: PipelineConfig, styles: Sequence[str]
) -> dict[str, AsyncModelClient]:
    """One client per distinct effective model config (after style overrides)."""
    client_cache: dict[ModelStageConfig, AsyncModelClient] = {}
    clients: dict[str, AsyncModelClient] = {}
    for style in styles:
        model_cfg = cfg.inference.captions.model_for_style(style)
        if model_cfg not in client_cache:
            client_cache[model_cfg] = _create_stage_client(model_cfg)
        clients[style] = client_cache[model_cfg]

    return clients


def _create_stage_client(model_cfg: ModelStageConfig) -> AsyncModelClient:
    return create_async_model_client(
        provider=model_cfg.provider,
        model=model_cfg.model,
        temperature=model_cfg.temperature,
        max_tokens=model_cfg.max_tokens,
        timeout_seconds=model_cfg.timeout_seconds,
    )


def _resolve_analysis_prompt(cfg: PipelineConfig) -> Prompt:
    prompt_name = cfg.inference.analysis.prompt
    if cfg.preprocessing.encoding.upload_mode == "frames":
        prompt_name = FRAME_PROMPT_MAP.get(prompt_name, prompt_name)
    return load_prompt(prompt_name)


async def caption_videos(
    cfg: PipelineConfig,
    tasks: Sequence[VideoTask | InvalidTask],
    *,
    videos_dir: Path,
    skip_download: bool = False,
) -> list[VideoResult]:
    """Caption every task; invalid input records become ``failed`` results in place.

    ``videos_dir`` holds downloads (or, with ``skip_download``, existing local files
    named ``{task_id}{ext}``). Model clients are created here, and only for the
    known styles the tasks request (after per-style overrides), so API keys are
    only needed for providers that will actually be called.
    """
    resolve_styles = _make_styles_resolver(cfg)
    valid = [task for task in tasks if isinstance(task, VideoTask)]
    needed_styles = _needed_styles(valid, resolve_styles)

    if not needed_styles:
        processed = [unsupported_styles_result(t.task_id, resolve_styles(t)) for t in valid]
    else:
        processed = await run_workflow_tasks(
            valid,
            vlm_client=_create_stage_client(cfg.inference.analysis.stage()),
            caption_clients=_build_caption_clients(cfg, needed_styles),
            caption_params_for_style=lambda style: _caption_params_for_style(cfg, style),
            analysis_prompt=_resolve_analysis_prompt(cfg),
            videos_dir=videos_dir,
            styles_resolver=resolve_styles,
            config=cfg.execution,
            preprocessing=cfg.preprocessing,
            skip_download=skip_download,
        )

    results = iter(processed)
    return [
        next(results)
        if isinstance(task, VideoTask)
        else VideoResult.failure(task.task_id, f"Invalid task: {task.error}")
        for task in tasks
    ]

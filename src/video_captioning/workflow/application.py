"""Bind the validated application settings to the caption workflow."""

from collections.abc import Callable

import structlog

from video_captioning.config import AppConfig, ModelStageConfig
from video_captioning.io.input import VideoTask
from video_captioning.models.api import create_async_model_client
from video_captioning.models.caption_generation import list_caption_styles
from video_captioning.models.client import AsyncModelClient
from video_captioning.models.prompts import Prompt, load_prompt
from video_captioning.workflow.async_pipeline import CaptionParams, CaptionResult, run_workflow_tasks

FRAME_PROMPT_MAP = {
    "detailed_chronological": "detailed_chronological_frames",
}

log = structlog.get_logger(__name__)

def _make_styles_resolver(cfg: AppConfig) -> Callable[[VideoTask], list[str]]:
    default_styles = cfg.captions.configured_styles()

    def _resolve_styles(task: VideoTask) -> list[str]:
        styles = task.get("styles")
        if styles is not None:
            if not isinstance(styles, list) or not all(isinstance(style, str) for style in styles):
                raise ValueError("task styles must be a list of strings")
            return styles
        if default_styles is not None:
            return default_styles
        return list_caption_styles()

    return _resolve_styles


def _empty_captions(task: VideoTask, cfg: AppConfig) -> dict[str, str]:
    resolver = _make_styles_resolver(cfg)
    try:
        styles = resolver(task)
    except ValueError:
        styles = cfg.captions.configured_styles() or list_caption_styles()
    return {style: "" for style in styles}


def _caption_params_for_style(cfg: AppConfig, style: str) -> CaptionParams:
    model_cfg = cfg.captions.model_for_style(style)
    return {
        "temperature": model_cfg.temperature,
        "max_tokens": model_cfg.max_tokens,
        "timeout_seconds": model_cfg.timeout_seconds,
    }


def _build_caption_clients(cfg: AppConfig) -> dict[str, AsyncModelClient]:
    client_cache: dict[ModelStageConfig, AsyncModelClient] = {}
    clients: dict[str, AsyncModelClient] = {}

    known_styles = set(list_caption_styles())
    configured = cfg.captions.configured_styles()
    style_names = set(configured or known_styles)
    style_names.update(known_styles)

    for style in style_names:
        model_cfg = cfg.captions.model_for_style(style)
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


def _resolve_analysis_prompt(cfg: AppConfig) -> Prompt:
    prompt_name = cfg.vlm.prompt
    if cfg.pipeline.preprocessing.upload_mode == "frames":
        prompt_name = FRAME_PROMPT_MAP.get(prompt_name, prompt_name)
    return load_prompt(prompt_name)


async def caption_videos(cfg: AppConfig, tasks: list[VideoTask]) -> list[CaptionResult]:
    vlm_client = _create_stage_client(cfg.vlm.model)
    caption_clients = _build_caption_clients(cfg)
    analysis_prompt = _resolve_analysis_prompt(cfg)

    def on_error(task: VideoTask, error: Exception) -> CaptionResult:
        task_id = task.get("task_id", "unknown")
        log.error("workflow_task_failed", task_id=task_id, error=str(error))
        return {
            "task_id": task_id,
            "captions": _empty_captions(task, cfg),
        }

    return await run_workflow_tasks(
        tasks,
        vlm_client=vlm_client,
        caption_clients=caption_clients,
        caption_params_for_style=lambda style: _caption_params_for_style(cfg, style),
        analysis_prompt=analysis_prompt,
        videos_dir=cfg.input.videos_dir,
        styles_resolver=_make_styles_resolver(cfg),
        config=cfg.pipeline.concurrency,
        options=cfg.pipeline.preprocessing,
        skip_download=cfg.input.skip_download,
        on_error=on_error,
    )

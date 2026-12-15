"""Bind the validated application settings to the caption workflow."""

from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Protocol

from video_captioning.config import ModelStageConfig, PipelineConfig
from video_captioning.inference import (
    Captioner,
    ChatModel,
    StyleModel,
    VideoAnalyzer,
    create_async_chat_client,
    list_caption_styles,
)
from video_captioning.schemas import InvalidTask, VideoResult, VideoTask
from video_captioning.workflow.async_pipeline import run_workflow_tasks, unsupported_styles_result


class OwnedChatModel(ChatModel, Protocol):
    """A chat model the application creates and therefore must close."""

    async def aclose(self) -> None: ...


ClientFactory = Callable[..., OwnedChatModel]
"""Called with ``provider``, ``model``, ``temperature``, ``max_tokens`` and
``timeout_seconds``; ``create_async_chat_client`` by default."""


def _make_styles_resolver(cfg: PipelineConfig) -> Callable[[VideoTask], list[str]]:
    default_styles = cfg.inference.captions.configured_styles() or list_caption_styles()

    def _resolve_styles(task: VideoTask) -> list[str]:
        return list(task.styles) if task.styles is not None else list(default_styles)

    return _resolve_styles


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


class _Clients:
    """Creates one client per distinct model config and closes them all on exit."""

    def __init__(self, factory: ClientFactory, stack: AsyncExitStack) -> None:
        self._factory = factory
        self._stack = stack
        self._cache: dict[ModelStageConfig, OwnedChatModel] = {}

    def get(self, model_cfg: ModelStageConfig) -> OwnedChatModel:
        if model_cfg not in self._cache:
            client = self._factory(
                provider=model_cfg.provider,
                model=model_cfg.model,
                temperature=model_cfg.temperature,
                max_tokens=model_cfg.max_tokens,
                timeout_seconds=model_cfg.timeout_seconds,
            )
            self._stack.push_async_callback(client.aclose)
            self._cache[model_cfg] = client
        return self._cache[model_cfg]


def _build_captioner(cfg: PipelineConfig, styles: Sequence[str], clients: _Clients) -> Captioner:
    """Per-style overrides decide the model; equal configs share one client."""
    captions = cfg.inference.captions
    style_models = {}
    for style in styles:
        model_cfg = captions.model_for_style(style)
        style_models[style] = StyleModel(
            clients.get(model_cfg),
            temperature=model_cfg.temperature,
            max_tokens=model_cfg.max_tokens,
            timeout_seconds=model_cfg.timeout_seconds,
        )
    return Captioner(style_models)


async def caption_videos(
    cfg: PipelineConfig,
    tasks: Sequence[VideoTask | InvalidTask],
    *,
    videos_dir: Path,
    skip_download: bool = False,
    client_factory: ClientFactory | None = None,
) -> list[VideoResult]:
    """Caption every task; invalid input records become ``failed`` results in place.

    ``videos_dir`` holds downloads (or, with ``skip_download``, existing local files
    named ``{task_id}{ext}``). Model clients are created here, only for the known
    styles the tasks request (after per-style overrides), so API keys are only
    needed for providers that will actually be called. All created clients are
    closed before returning, also when the run fails.
    """
    resolve_styles = _make_styles_resolver(cfg)
    valid = [task for task in tasks if isinstance(task, VideoTask)]
    needed_styles = _needed_styles(valid, resolve_styles)

    if not needed_styles:
        processed = [unsupported_styles_result(t.task_id, resolve_styles(t)) for t in valid]
    else:
        async with AsyncExitStack() as stack:
            clients = _Clients(client_factory or create_async_chat_client, stack)
            analysis = cfg.inference.analysis
            processed = await run_workflow_tasks(
                valid,
                analyzer=VideoAnalyzer(clients.get(analysis.stage()), analysis.prompt),
                captioner=_build_captioner(cfg, needed_styles, clients),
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

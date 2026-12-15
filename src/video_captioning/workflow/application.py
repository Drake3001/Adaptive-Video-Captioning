"""Bind the validated application settings to the caption workflow."""

from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Protocol

from video_captioning.config import ModelStageConfig, PipelineConfig
from video_captioning.inference import (
    Captioner,
    ChatModel,
    ModelConfigError,
    StyleModel,
    VideoAnalyzer,
    create_async_chat_client,
    list_caption_styles,
)
from video_captioning.schemas import InvalidTask, VideoResult, VideoTask
from video_captioning.workflow.async_pipeline import run_workflow_tasks, unsupported_styles_result
from video_captioning.workflow.errors import public_error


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


def _build_captioner(
    cfg: PipelineConfig, styles: Sequence[str], clients: _Clients
) -> tuple[Captioner, dict[str, str]]:
    """Per-style overrides decide the model; equal configs share one client.

    A style whose client cannot be configured (e.g. its provider has no API key)
    is left out of the captioner and returned with a safe reason, so it fails
    on its own instead of blocking the other styles.
    """
    captions = cfg.inference.captions
    style_models = {}
    unavailable: dict[str, str] = {}
    for style in styles:
        model_cfg = captions.model_for_style(style)
        try:
            client = clients.get(model_cfg)
        except ModelConfigError as error:
            unavailable[style] = public_error(error)
            continue
        style_models[style] = StyleModel(
            client,
            temperature=model_cfg.temperature,
            max_tokens=model_cfg.max_tokens,
            timeout_seconds=model_cfg.timeout_seconds,
        )
    return Captioner(style_models), unavailable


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
    needed for providers that will actually be called. A style whose client
    cannot be configured fails on its own; tasks left without any available
    style fail without being downloaded or preprocessed. A configuration error
    of the shared analysis model still stops the run. All created clients are
    closed before returning, also when the run fails or is cancelled (only
    after every task using them has finished).
    """
    resolve_styles = _make_styles_resolver(cfg)
    valid = [task for task in tasks if isinstance(task, VideoTask)]
    needed_styles = _needed_styles(valid, resolve_styles)

    async with AsyncExitStack() as stack:
        clients = _Clients(client_factory or create_async_chat_client, stack)
        captioner, unavailable = _build_captioner(cfg, needed_styles, clients)
        if not captioner.styles:
            processed = [
                unsupported_styles_result(t.task_id, resolve_styles(t), unavailable) for t in valid
            ]
        else:
            analysis = cfg.inference.analysis
            processed = await run_workflow_tasks(
                valid,
                analyzer=VideoAnalyzer(clients.get(analysis.stage()), analysis.prompt),
                captioner=captioner,
                videos_dir=videos_dir,
                styles_resolver=resolve_styles,
                config=cfg.execution,
                preprocessing=cfg.preprocessing,
                skip_download=skip_download,
                unavailable_styles=unavailable,
            )

    results = iter(processed)
    return [
        next(results)
        if isinstance(task, VideoTask)
        else VideoResult.failure(task.task_id, f"Invalid task: {task.error}")
        for task in tasks
    ]

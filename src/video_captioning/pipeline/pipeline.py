"""The public pipeline object: composition of its parts and their lifecycle.

    async with Pipeline.from_config(config) as pipeline:
        results = await pipeline.run(tasks)

``from_config`` builds model clients from a validated :class:`PipelineConfig`
(lazily, only for the styles the tasks of a run request). The constructor
takes ready collaborators instead, so tests and other applications can inject
fakes without a CLI, YAML or API keys.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

from video_captioning.config import ConcurrencyConfig, ModelStageConfig, PipelineConfig
from video_captioning.inference import (
    Captioner,
    ChatModel,
    ModelConfigError,
    StyleModel,
    VideoAnalyzer,
    create_async_chat_client,
    list_caption_styles,
)
from video_captioning.pipeline.contracts import Analyzer, CaptionWriter, PreprocessFn, VideoSource
from video_captioning.pipeline.errors import public_error
from video_captioning.pipeline.execution import wait_until_done
from video_captioning.pipeline.metrics import PreprocessOutcome, TaskOutcome
from video_captioning.pipeline.orchestrator import (
    preprocess_video_tasks,
    run_video_tasks,
    unsupported_styles_result,
)
from video_captioning.preprocessing import PreprocessingConfig, process_video
from video_captioning.schemas import InvalidTask, VideoResult, VideoTask, reject_duplicate_ids
from video_captioning.storage import VideoStore

DEFAULT_VIDEOS_DIR = Path("videos")


class OwnedChatModel(ChatModel, Protocol):
    """A chat model the pipeline creates and therefore must close."""

    async def aclose(self) -> None: ...


ClientFactory = Callable[..., OwnedChatModel]
"""Called with ``provider``, ``model``, ``temperature``, ``max_tokens`` and
``timeout_seconds``; ``create_async_chat_client`` by default."""


@dataclass
class _Binding:
    """The model-facing collaborators of one run."""

    analyzer: Analyzer | None
    captioner: CaptionWriter
    unavailable: Mapping[str, str] = field(default_factory=dict)


Binder = Callable[[Sequence[str]], _Binding]


class _Clients:
    """Creates one client per distinct model config; ``stack`` closes them all."""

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


def _config_binder(cfg: PipelineConfig, clients: _Clients) -> Binder:
    """Per-style overrides decide the model; equal configs share one client.

    A style whose client cannot be configured (e.g. its provider has no API
    key) is left out of the captioner with a safe reason, so it fails on its
    own. The analysis client is created only when some style is usable; its
    configuration error stops the run.
    """
    captions = cfg.inference.captions
    analysis = cfg.inference.analysis

    def bind(styles: Sequence[str]) -> _Binding:
        style_models: dict[str, StyleModel] = {}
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
        captioner = Captioner(style_models)
        analyzer = (
            VideoAnalyzer(clients.get(analysis.stage()), analysis.prompt) if style_models else None
        )
        return _Binding(analyzer, captioner, unavailable)

    return bind


class Pipeline:
    """Captions videos: fetch → preprocess → analyse → one caption per style.

    Tasks run concurrently within the ``execution`` limits (download threads,
    a CPU process pool for preprocessing, shared model slots); results keep the
    input order. Invalid records and repeated task ids fail in place before
    any I/O; a failing task or style does not stop the others; cancellation
    cancels and awaits every task before it propagates.

    The pipeline owns the clients ``from_config`` created and closes them in
    :meth:`aclose` (or at the end of ``async with``), only after every running
    :meth:`run` has finished.
    """

    def __init__(
        self,
        analyzer: Analyzer,
        captioner: CaptionWriter,
        *,
        videos: VideoSource,
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        execution: ConcurrencyConfig = ConcurrencyConfig(),
        default_styles: Sequence[str] | None = None,
        preprocess_fn: PreprocessFn = process_video,
    ) -> None:
        """Compose a pipeline from ready parts (nothing is owned or closed).

        ``default_styles`` applies to tasks without ``styles`` (all packaged
        caption styles by default). ``preprocess_fn`` runs in a process pool
        and must be picklable.
        """
        binding = _Binding(analyzer, captioner)
        self._init(
            lambda _styles: binding,
            videos=videos,
            preprocessing=preprocessing,
            execution=execution,
            default_styles=default_styles,
            preprocess_fn=preprocess_fn,
            resources=AsyncExitStack(),
        )

    def _init(
        self,
        binder: Binder,
        *,
        videos: VideoSource,
        preprocessing: PreprocessingConfig,
        execution: ConcurrencyConfig,
        default_styles: Sequence[str] | None,
        preprocess_fn: PreprocessFn,
        resources: AsyncExitStack,
    ) -> None:
        self._bind = binder
        self.videos = videos
        self.preprocessing = preprocessing
        self.execution = execution
        if isinstance(default_styles, (str, bytes)):
            raise TypeError("default_styles must be a sequence of style names")
        styles = list_caption_styles() if default_styles is None else default_styles
        if not styles or any(not isinstance(s, str) or not s.strip() for s in styles):
            raise ValueError("default_styles must contain non-empty style names")
        self.default_styles = [s.strip() for s in styles]
        if len(set(self.default_styles)) != len(self.default_styles):
            raise ValueError("default_styles must not contain duplicates")
        self._preprocess_fn = preprocess_fn
        self._resources = resources
        self._active_runs = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._run_lock = asyncio.Lock()
        self._closed = False
        self._closing: asyncio.Future[None] | None = None

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        *,
        videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
        download: bool = True,
        videos: VideoSource | None = None,
        client_factory: ClientFactory | None = None,
    ) -> Self:
        """Build the pipeline a :class:`PipelineConfig` describes.

        Videos are downloaded into ``videos_dir`` (or, with ``download=False``,
        read from existing ``{task_id}{ext}`` files there) unless ``videos``
        replaces that source. Model clients are created on first use and only
        for the known styles a run requests (after per-style overrides), so
        API keys are needed only for providers that will actually be called.
        """
        pipeline = cls.__new__(cls)
        resources = AsyncExitStack()
        clients = _Clients(client_factory or create_async_chat_client, resources)
        pipeline._init(
            _config_binder(config, clients),
            videos=videos or VideoStore(videos_dir, download=download),
            preprocessing=config.preprocessing,
            execution=config.execution,
            default_styles=config.inference.captions.configured_styles(),
            preprocess_fn=process_video,
            resources=resources,
        )
        return pipeline

    # -- lifecycle -----------------------------------------------------------

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Refuse new runs, wait for every started one, then close owned clients once.

        All calls share one closing task. A cancelled caller still waits for it
        to finish (also when cancelled repeatedly, e.g. in ``__aexit__``) and
        then re-raises its cancellation; every caller, also a later one, sees
        the same outcome, including an error from closing a client.
        """
        self._closed = True
        if self._closing is None:
            self._closing = asyncio.ensure_future(self._close())
        await wait_until_done(self._closing)
        self._closing.result()

    async def _close(self) -> None:
        await self._idle.wait()
        await self._resources.aclose()

    # -- running -------------------------------------------------------------

    def styles_for(self, task: VideoTask) -> list[str]:
        return list(task.styles) if task.styles is not None else list(self.default_styles)

    async def run(self, tasks: Sequence[VideoTask | InvalidTask]) -> list[VideoResult]:
        """Caption every task; one :class:`VideoResult` per entry, in input order."""
        return [outcome.result for outcome in await self.run_detailed(tasks)]

    async def run_detailed(self, tasks: Sequence[VideoTask | InvalidTask]) -> list[TaskOutcome]:
        """Like :meth:`run`, plus per-task stage timings and ``failed_stage``.

        Entries must be :class:`VideoTask` or :class:`InvalidTask` (``TypeError``
        otherwise). Validation happens before any I/O: an ``InvalidTask``, or a
        task whose id repeats an earlier one (case-insensitively), becomes a
        ``failed`` result in place; a repeated id is reported as ``#{index}``.
        """
        entries = _checked_entries(tasks)
        async with self._running():
            valid = [entry for entry in entries if isinstance(entry, VideoTask)]
            processed = await self._caption(valid)
        outcomes = iter(processed)
        return [
            next(outcomes)
            if isinstance(entry, VideoTask)
            else TaskOutcome(
                result=VideoResult.failure(entry.task_id, f"Invalid task: {entry.error}"),
                failed_stage="input",
            )
            for entry in entries
        ]

    async def preprocess_detailed(
        self, tasks: Sequence[VideoTask | InvalidTask]
    ) -> list[PreprocessOutcome]:
        """Fetch and preprocess every task without any model, client or key.

        Same validation, stage limits, ordering and cleanup as :meth:`run`;
        styles are ignored. Returns metrics only (no images), for benchmarks.
        """
        entries = _checked_entries(tasks)
        async with self._running():
            valid = [entry for entry in entries if isinstance(entry, VideoTask)]
            processed = await preprocess_video_tasks(
                valid,
                videos=self.videos,
                config=self.execution,
                preprocessing=self.preprocessing,
                preprocess_fn=self._preprocess_fn,
            )
        outcomes = iter(processed)
        return [
            next(outcomes)
            if isinstance(entry, VideoTask)
            else PreprocessOutcome(
                task_id=entry.task_id,
                status="failed",
                error=f"Invalid task: {entry.error}",
                failed_stage="input",
            )
            for entry in entries
        ]

    @asynccontextmanager
    async def _running(self) -> AsyncIterator[None]:
        """Track a run so :meth:`aclose` waits for it; refuse runs once closing.

        Runs of one pipeline execute one after another (tasks within a run stay
        concurrent): the stage limits then hold per instance, and two runs
        cannot work on files of the same task id at the same time.
        """
        if self._closed:
            raise RuntimeError("Pipeline is closed")
        self._active_runs += 1
        self._idle.clear()
        try:
            async with self._run_lock:
                yield
        finally:
            self._active_runs -= 1
            if self._active_runs == 0:
                self._idle.set()

    async def _caption(self, valid: list[VideoTask]) -> list[TaskOutcome]:
        binding = self._bind(_known_styles(valid, self.styles_for))
        if binding.analyzer is None:
            return [
                TaskOutcome(
                    result=unsupported_styles_result(t.task_id, self.styles_for(t), binding.unavailable),
                    failed_stage="captions",
                )
                for t in valid
            ]
        return await run_video_tasks(
            valid,
            analyzer=binding.analyzer,
            captioner=binding.captioner,
            videos=self.videos,
            styles_resolver=self.styles_for,
            config=self.execution,
            preprocessing=self.preprocessing,
            preprocess_fn=self._preprocess_fn,
            unavailable_styles=binding.unavailable,
        )


def _checked_entries(tasks: Sequence[VideoTask | InvalidTask]) -> list[VideoTask | InvalidTask]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise TypeError("tasks must be a sequence of VideoTask or InvalidTask")
    wrong = [
        f"[{i}] {type(entry).__name__}"
        for i, entry in enumerate(tasks)
        if not isinstance(entry, (VideoTask, InvalidTask))
    ]
    if wrong:
        raise TypeError(f"tasks must be VideoTask or InvalidTask, got {', '.join(wrong)}")
    return reject_duplicate_ids(tasks)


def _known_styles(tasks: Sequence[VideoTask], styles_for: Callable[[VideoTask], list[str]]) -> list[str]:
    """Known styles the tasks request, in first-seen order.

    Unknown names are left out: they fail per style without a client, so they
    must not force credentials for a provider nobody uses.
    """
    known = set(list_caption_styles())
    needed: dict[str, None] = {}
    for task in tasks:
        needed.update((style, None) for style in styles_for(task) if style in known)
    return list(needed)

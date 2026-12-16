"""One benchmark path for every mode: ``Pipeline.preprocess_detailed`` or,
with model inference explicitly enabled, ``Pipeline.run_detailed``.

Each run builds its pipeline with ``Pipeline.from_config`` and closes it, so
read snapshots and model clients are cleaned up by the pipeline itself.
A preprocessing-only run passes a client factory that refuses to create any
model client: it needs no API key and cannot call a model.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from benchmarks.config import Mode
from benchmarks.report import FULL_TIMINGS, PREPROCESS_TIMINGS, full_record, preprocess_record, summarize
from video_captioning.config import PipelineConfig
from video_captioning.pipeline import InvalidTask, Pipeline, VideoSource, VideoTask

Stage = Literal["preprocess", "full"]
Tasks = Sequence[VideoTask | InvalidTask]


class InferenceDisabled(RuntimeError):
    """A model client was requested by a preprocessing-only benchmark."""


def _no_model_clients(**_settings: Any) -> Any:
    raise InferenceDisabled("model inference is disabled for this benchmark")


async def _run_once_timed(
    config: PipelineConfig,
    tasks: Tasks,
    *,
    stage: Stage,
    videos_dir: Path,
    download: bool,
    include_captions: bool = False,
    videos: VideoSource | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], float]:
    factory = client_factory if stage == "full" else _no_model_clients
    started = time.perf_counter()
    async with Pipeline.from_config(
        config, videos_dir=videos_dir, download=download, videos=videos, client_factory=factory
    ) as pipeline:
        if stage == "full":
            outcomes = await pipeline.run_detailed(tasks)
            records = [full_record(o, include_captions=include_captions) for o in outcomes]
        else:
            records = [preprocess_record(o) for o in await pipeline.preprocess_detailed(tasks)]
    wall_s = time.perf_counter() - started
    timings = FULL_TIMINGS if stage == "full" else PREPROCESS_TIMINGS
    run = {"wall_s": round(wall_s, 4), "summary": summarize(records, wall_s, timings), "tasks": records}
    return run, wall_s


async def run_once(
    config: PipelineConfig,
    tasks: Tasks,
    *,
    stage: Stage,
    videos_dir: Path,
    download: bool,
    include_captions: bool = False,
    videos: VideoSource | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """One run over all tasks: task records, wall time and its summary.

    ``client_factory`` (``full`` only) defaults to the pipeline's own.
    """
    run, _ = await _run_once_timed(
        config,
        tasks,
        stage=stage,
        videos_dir=videos_dir,
        download=download,
        include_captions=include_captions,
        videos=videos,
        client_factory=client_factory,
    )
    return run


def settings(config: PipelineConfig, stage: Stage) -> dict[str, Any]:
    """The effective settings a mode ran with (no paths or secrets are in the config)."""
    data = config.model_dump(mode="json")
    if stage == "full" and isinstance(config.inference.captions.styles, dict):
        data["inference"]["captions"]["styles"] = {
            name: (None if override is None else override.model_dump(mode="json", exclude_unset=True))
            for name, override in config.inference.captions.styles.items()
        }
    keep = ("preprocessing", "execution", "inference") if stage == "full" else ("preprocessing", "execution")
    return {key: data[key] for key in keep}


async def run_benchmark(
    configs: Mapping[Mode, PipelineConfig],
    tasks: Tasks,
    *,
    stage: Stage,
    runs: int,
    videos_dir: Path,
    download: bool,
    include_captions: bool = False,
    videos: VideoSource | None = None,
    client_factory: Callable[..., Any] | None = None,
    on_run: Callable[[Mode, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run every mode ``runs`` times over the same tasks; returns the report."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    timings = FULL_TIMINGS if stage == "full" else PREPROCESS_TIMINGS
    modes: dict[str, Any] = {}
    for mode, config in configs.items():
        results = []
        total_wall_s = 0.0
        for index in range(runs):
            run, wall_s = await _run_once_timed(
                config, tasks, stage=stage, videos_dir=videos_dir, download=download,
                include_captions=include_captions, videos=videos, client_factory=client_factory,
            )
            total_wall_s += wall_s
            run["run"] = index + 1
            results.append(run)
            if on_run is not None:
                on_run(mode, index + 1, run)
        all_records = [record for run in results for record in run["tasks"]]
        modes[mode] = {
            "settings": settings(config, stage),
            "overall": summarize(all_records, total_wall_s, timings),
            "runs": results,
        }
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": stage,
        "runs_per_mode": runs,
        "task_count": len(tasks),
        "download": download,
        "captions_included": include_captions and stage == "full",
        "modes": modes,
    }

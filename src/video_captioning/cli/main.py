"""Typer command-line interface for ``video-caption``."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import structlog
import typer
from pydantic import ValidationError

from video_captioning.cli.paths import DEFAULT_VIDEOS_DIR
from video_captioning.config import (
    ConfigError,
    PipelineConfig,
    load_pipeline_config,
    resolve_config_path,
)
from video_captioning.inference import ModelConfigError
from video_captioning.pipeline import Pipeline
from video_captioning.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    VideoProcessor,
)
from video_captioning.schemas import InvalidTask, VideoResult, VideoTask
from video_captioning.storage import read_tasks, write_results

log = structlog.get_logger(__name__)

app = typer.Typer(
    name="video-caption",
    help="Video analysis and styled caption generation CLI.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

config_app = typer.Typer(
    name="config",
    help="Inspect and validate pipeline configuration.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")


@app.callback()
def _root_callback() -> None:
    """Video analysis and styled caption generation CLI."""


@config_app.callback()
def _config_callback() -> None:
    """Inspect and validate pipeline configuration."""


class SamplingMethodOption(StrEnum):
    adaptive = "adaptive"
    uniform = "uniform"


class UploadModeOption(StrEnum):
    grid = "grid"
    frames = "frames"


async def _execute_pipeline(
    cfg: PipelineConfig,
    entries: Sequence[VideoTask | InvalidTask],
    videos_dir: Path,
    *,
    download: bool,
) -> list[VideoResult]:
    async with Pipeline.from_config(cfg, videos_dir=videos_dir, download=download) as pipeline:
        return await pipeline.run(entries)


def _run_pipeline(
    config: str | Path | None = None,
    tasks: str | Path | None = None,
    output: str | Path | None = None,
    videos_dir: str | Path | None = None,
    skip_download: bool = False,
    *,
    stage: list[str] | None = None,
) -> list[VideoResult]:
    import video_captioning.cli as cli_pkg

    if stage is not None:
        stage[0] = "config"
    project_root = cli_pkg._project_root()
    cfg = load_pipeline_config(
        Path(config) if config is not None else None,
        project_root=project_root,
    )
    tasks_path = Path(tasks) if tasks is not None else cli_pkg._default_tasks_path(project_root)
    output_path = Path(output) if output is not None else cli_pkg._default_output_path(project_root)
    videos_path = Path(videos_dir) if videos_dir is not None else project_root / DEFAULT_VIDEOS_DIR

    if stage is not None:
        stage[0] = "input"
    entries = read_tasks(tasks_path)

    if stage is not None:
        stage[0] = "pipeline"
    results = asyncio.run(_execute_pipeline(cfg, entries, videos_path, download=not skip_download))

    if stage is not None:
        stage[0] = "output"
    write_results(results, output_path)
    log.info(
        "pipeline_complete",
        task_count=len(results),
        failed=sum(result.status == "failed" for result in results),
        partial=sum(result.status == "partial" for result in results),
        output_path=str(output_path),
    )
    return results


def run_pipeline(
    config: str | Path | None = None,
    tasks: str | Path | None = None,
    output: str | Path | None = None,
    videos_dir: str | Path | None = None,
    skip_download: bool = False,
) -> list[VideoResult]:
    """Load configuration and tasks, run the pipeline, and write the results JSON.

    Default paths are resolved relative to the project root (with container mounts
    taking precedence when present). Explicit relative config paths are checked in
    the current working directory and then the project root; explicit task, output,
    and video paths are resolved relative to the current working directory.
    """
    return _run_pipeline(
        config=config,
        tasks=tasks,
        output=output,
        videos_dir=videos_dir,
        skip_download=skip_download,
    )


@app.command("run")
def run_command(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="Pipeline YAML (default: /config/pipeline.yaml if mounted, else config/pipeline.yaml).",
        ),
    ] = None,
    tasks: Annotated[
        Path | None,
        typer.Option(
            "--tasks",
            help="Tasks JSON (default: /input/tasks.json if present, else input/tasks.json).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Results JSON (default: /output/results.json if /output exists, else output/results.json).",
        ),
    ] = None,
    videos_dir: Annotated[
        Path | None,
        typer.Option(
            "--videos-dir",
            help="Download directory or location of local videos (default: videos/).",
        ),
    ] = None,
    skip_download: Annotated[
        bool,
        typer.Option(
            "--skip-download",
            help="Use existing videos_dir/{task_id}{ext} files instead of downloading.",
        ),
    ] = False,
) -> None:
    """Caption the videos listed in a tasks file."""
    import video_captioning.cli as cli_pkg

    cli_pkg.configure_cli_logging()
    stage = ["config"]
    try:
        if cli_pkg.run_pipeline is run_pipeline:
            _run_pipeline(
                config=config,
                tasks=tasks,
                output=output,
                videos_dir=videos_dir,
                skip_download=skip_download,
                stage=stage,
            )
        else:
            stage[0] = "external"
            cli_pkg.run_pipeline(
                config=config,
                tasks=tasks,
                output=output,
                videos_dir=videos_dir,
                skip_download=skip_download,
            )
    except (ConfigError, ModelConfigError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=2) from None
    except ValueError as error:
        if stage[0] in {"config", "input"}:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(code=2) from None
        raise
    except OSError as error:
        code = 2 if stage[0] in {"config", "input"} else 1
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=code) from None


def _resolve_preprocessing_config(
    config: Path | None,
    *,
    method: SamplingMethodOption | None,
    upload_mode: UploadModeOption | None,
    max_frames: int | None,
    project_root: Path,
) -> PreprocessingConfig:
    base = (
        load_pipeline_config(config, project_root=project_root).preprocessing
        if config is not None
        else PreprocessingConfig()
    )
    if method is None and upload_mode is None and max_frames is None:
        return base

    data = base.model_dump(mode="json", exclude_unset=True)
    if method is not None:
        sampling = data.setdefault("sampling", {})
        sampling["method"] = method.value
        if method == SamplingMethodOption.uniform:
            for key in ("allocation", "scoring", "seed"):
                sampling.pop(key, None)
    if max_frames is not None:
        sampling = data.setdefault("sampling", {})
        sampling["max_frames"] = max_frames
    if upload_mode is not None:
        encoding = data.setdefault("encoding", {})
        encoding["upload_mode"] = upload_mode.value
    try:
        return PreprocessingConfig.model_validate(data)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
            for item in error.errors(include_url=False)
        )
        raise ConfigError(f"Invalid preprocessing settings: {details}") from error


@app.command("preprocess")
def preprocess_command(
    video: Annotated[
        Path,
        typer.Argument(help="Local video file to preprocess."),
    ],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional pipeline YAML providing base preprocessing settings."),
    ] = None,
    method: Annotated[
        SamplingMethodOption | None,
        typer.Option("--method", help="Frame sampling method."),
    ] = None,
    upload_mode: Annotated[
        UploadModeOption | None,
        typer.Option("--upload-mode", help="Frame encoding mode."),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", help="Maximum number of frames to sample."),
    ] = None,
) -> None:
    """Preprocess a single local video offline (no API keys required)."""
    import video_captioning.cli as cli_pkg

    try:
        prep_config = _resolve_preprocessing_config(
            config,
            method=method,
            upload_mode=upload_mode,
            max_frames=max_frames,
            project_root=cli_pkg._project_root(),
        )
        result = VideoProcessor(prep_config).process(video)
    except (ConfigError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=2) from None
    except PreprocessingError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from None

    meta = result.metadata
    typer.echo(
        f"{video}: {result.post_pruned_count} frames -> {len(result.grids)} grids / "
        f"{len(result.frames_b64)} frames, duration={meta.duration_sec:.1f}s, "
        f"size={meta.width}x{meta.height}"
    )


@config_app.command("validate")
def config_validate_command(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="Pipeline YAML path (default: /config/pipeline.yaml if mounted, else config/pipeline.yaml)."
        ),
    ] = None,
) -> None:
    """Validate a pipeline YAML configuration offline (no API keys required)."""
    import video_captioning.cli as cli_pkg

    project_root = cli_pkg._project_root()
    try:
        resolved = resolve_config_path(path, project_root)
        cfg = load_pipeline_config(resolved, project_root=project_root)
    except ConfigError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=2) from None

    styles = cfg.inference.captions.configured_styles()
    styles_summary = ", ".join(styles) if styles is not None else "all"
    typer.echo(
        f"Valid config: {resolved} "
        f"(sampling={cfg.preprocessing.sampling.method}, "
        f"upload_mode={cfg.preprocessing.encoding.upload_mode}, "
        f"prompt={cfg.inference.analysis.prompt}, "
        f"styles=[{styles_summary}])"
    )


def cli() -> None:
    """Console script entry point for ``video-caption``."""
    app()

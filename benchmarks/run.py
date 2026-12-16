"""Run a benchmark of the caption pipeline from a source checkout.

    uv run python -m benchmarks.run --tasks input/tasks.json --skip-download
    uv run python -m benchmarks.run --sampling proportional --set preprocessing.sampling.max_frames=16
    uv run python -m benchmarks.run --mode sequential --runs 3
    uv run python -m benchmarks.run --with-inference      # calls the configured models (may cost)

By default only fetching and preprocessing are measured: no model client is
created and no API key is needed. ``--with-inference`` runs the whole
pipeline. Both modes use the same settings except ``execution``. Keep the
videos and tasks unchanged between runs: each fetch reads its own snapshot,
but nothing ties separate runs to the same file contents.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.config import MODES, SAMPLINGS, BenchmarkConfigError, benchmark_config, mode_configs
from benchmarks.runner import run_benchmark
from benchmarks.show import format_summary
from video_captioning.cli_logging import configure_cli_logging
from video_captioning.config import ConfigError, load_pipeline_config
from video_captioning.storage import read_tasks, write_json

DEFAULT_OUTPUT_DIR = Path("output/benchmarks")


def _unique_report_path(output_dir: Path, stem: str) -> Path:
    candidate = output_dir / f"{stem}.json"
    suffix = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = output_dir / f"{stem}_{suffix}.json"
        suffix += 1
    return candidate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, help="pipeline YAML (default: as the run command)")
    parser.add_argument("--tasks", type=Path, default=Path("input/tasks.json"), help="tasks JSON")
    parser.add_argument("--videos-dir", type=Path, default=Path("videos"), help="video directory")
    parser.add_argument("--skip-download", action="store_true",
                        help="read existing {task_id}{ext} files instead of downloading")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both",
                        help="sequential: one video at a time, every stage limit 1; "
                             "parallel: the configured execution limits")
    parser.add_argument("--sampling", choices=SAMPLINGS, default="config",
                        help="frame selection; config keeps the YAML's choice")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. preprocessing.sampling.max_frames=16")
    parser.add_argument("--runs", type=int, default=1, help="repetitions per mode")
    parser.add_argument("--with-inference", action="store_true",
                        help="also run the VLM analysis and captions (needs API keys, may cost)")
    parser.add_argument("--include-captions", action="store_true",
                        help="keep caption texts in the report (with --with-inference)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="report directory")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.include_captions and not args.with_inference:
        parser.error("--include-captions needs --with-inference")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_cli_logging()
    try:
        base = load_pipeline_config(args.config, project_root=Path.cwd())
        config = benchmark_config(base, sampling=args.sampling, overrides=args.overrides)
    except (ConfigError, BenchmarkConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    modes = MODES if args.mode == "both" else (args.mode,)
    tasks = read_tasks(args.tasks)
    stage = "full" if args.with_inference else "preprocess"
    report = asyncio.run(run_benchmark(
        mode_configs(config, modes),
        tasks,
        stage=stage,
        runs=args.runs,
        videos_dir=args.videos_dir,
        download=not args.skip_download,
        include_captions=args.include_captions,
    ))
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    stem = f"bench_{stage}_{args.sampling}_{args.mode}_{stamp}"
    path = write_json(report, _unique_report_path(args.output_dir, stem))
    print(format_summary(report))
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

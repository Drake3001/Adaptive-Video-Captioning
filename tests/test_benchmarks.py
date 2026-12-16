"""Benchmarks (top-level ``benchmarks/``): configuration semantics, aggregates,
confidentiality, the public-API boundary and offline smoke runs.

No network and no real model: videos are synthetic, model clients are fakes.
"""

import ast
import asyncio
import errno
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import run as run_cli
from benchmarks import show
from benchmarks.config import (
    DEFAULT_GAUSSIAN_SEED,
    SEQUENTIAL_EXECUTION,
    BenchmarkConfigError,
    benchmark_config,
    mode_configs,
)
from benchmarks.report import UNKNOWN_STYLE, describe, error_category, full_record, summarize
from benchmarks.runner import run_benchmark, run_once, settings
from video_captioning.config import PipelineConfig
from video_captioning.pipeline import InvalidTask, TaskOutcome, VideoTask
from video_captioning.schemas import CaptionResult, VideoResult
from video_captioning.storage import snapshot as snapshot_module

REPO = Path(__file__).resolve().parents[1]
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
SECRET_URL = "https://cdn.private.test/{}.mp4?X-Amz-Signature=SIGNATURE_SECRET"

YAML = """
preprocessing:
  sampling:
    max_frames: 12
    allocation:
      method: proportional
      window_seconds: 2.0
inference:
  captions:
    model: base-model
    temperature: 0.5
    styles:
      formal:
        temperature: null
      sarcastic: {}
      humorous_tech:
        model: other-model
execution:
  max_download_workers: 3
  max_inference_workers: 5
"""


def _base(text: str = YAML) -> PipelineConfig:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pipeline.yaml"
        path.write_text(text, encoding="utf-8")
        return PipelineConfig.from_yaml(path)


class ConfigTests(unittest.TestCase):
    def test_style_overrides_keep_missing_versus_null(self) -> None:
        base = _base()
        for sampling in ("config", "uniform", "gaussian", "proportional"):
            config = benchmark_config(base, sampling=sampling)
            captions = config.inference.captions
            for style in ("formal", "sarcastic", "humorous_tech"):
                with self.subTest(sampling=sampling, style=style):
                    self.assertEqual(captions.model_for_style(style),
                                     base.inference.captions.model_for_style(style))
            self.assertIsNone(captions.model_for_style("formal").temperature)  # explicit null
            self.assertEqual(captions.model_for_style("sarcastic").temperature, 0.5)  # inherited

    def test_modes_differ_only_in_execution(self) -> None:
        config = benchmark_config(_base(), sampling="gaussian")
        configs = mode_configs(config, ("sequential", "parallel"))
        sequential, parallel = configs["sequential"], configs["parallel"]
        self.assertEqual(sequential.execution.model_dump(), SEQUENTIAL_EXECUTION)
        self.assertEqual((parallel.execution.max_download_workers, parallel.execution.max_inference_workers), (3, 5))
        self.assertIsNone(parallel.execution.max_in_flight_tasks)
        strip = lambda c: c.model_dump(exclude={"execution"})  # noqa: E731
        self.assertEqual(strip(sequential), strip(parallel))

    def test_sampling_choices(self) -> None:
        base = _base()
        uniform = benchmark_config(base, sampling="uniform").preprocessing.sampling
        self.assertEqual((uniform.method, uniform.scoring, uniform.max_frames), ("uniform", None, 12))
        gaussian = benchmark_config(base, sampling="gaussian").preprocessing.sampling
        self.assertEqual((gaussian.method, gaussian.allocation.method, gaussian.seed),
                         ("adaptive", "gaussian", DEFAULT_GAUSSIAN_SEED))
        proportional = benchmark_config(base, sampling="proportional").preprocessing.sampling
        self.assertEqual((proportional.allocation.method, proportional.allocation.window_seconds,
                          proportional.seed), ("proportional", 2.0, None))
        kept = benchmark_config(base).preprocessing.sampling
        self.assertEqual(kept, base.preprocessing.sampling)

    def test_gaussian_seed_is_fixed_only_when_missing(self) -> None:
        seeded = _base("preprocessing:\n  sampling:\n    seed: 7\n")
        self.assertEqual(benchmark_config(seeded).preprocessing.sampling.seed, 7)
        self.assertEqual(benchmark_config(_base("{}")).preprocessing.sampling.seed, DEFAULT_GAUSSIAN_SEED)
        explicit = benchmark_config(_base("{}"), overrides=["preprocessing.sampling.seed=3"])
        self.assertEqual(explicit.preprocessing.sampling.seed, 3)

    def test_overrides_are_validated_again(self) -> None:
        config = benchmark_config(_base(), overrides=["preprocessing.sampling.max_frames=16",
                                                     "execution.max_in_flight_tasks=2"])
        self.assertEqual((config.preprocessing.sampling.max_frames, config.execution.max_in_flight_tasks), (16, 2))
        for bad in (
            "preprocessing.sampling.max_frames=0",
            "preprocessing.unknown=1",
            "no-equals",
            "preprocessing.sampling.max_frames=null",
            "preprocessing.sampling.allocation=gaussian",
            "preprocessing.sampling.allocation=null",
            "preprocessing.sampling=bad",
            "preprocessing.sampling=null",
            "preprocessing=bad",
            "preprocessing=null",
        ):
            with self.subTest(override=bad), self.assertRaises(BenchmarkConfigError):
                benchmark_config(_base(), overrides=[bad])

    def test_full_settings_round_trip_preserves_style_overrides(self) -> None:
        config = benchmark_config(
            _base(),
            overrides=["inference.captions.styles.humorous_non_tech=null"],
        )
        dumped = settings(config, "full")
        self.assertEqual(
            dumped["inference"]["captions"]["styles"],
            {
                "formal": {"temperature": None},
                "sarcastic": {},
                "humorous_tech": {"model": "other-model"},
                "humorous_non_tech": None,
            },
        )
        self.assertEqual(dumped["preprocessing"], config.model_dump(mode="json")["preprocessing"])
        self.assertEqual(dumped["execution"], config.model_dump(mode="json")["execution"])
        reloaded = PipelineConfig.from_mapping(dumped)
        captions = reloaded.inference.captions
        self.assertIsNone(captions.model_for_style("formal").temperature)
        self.assertEqual(captions.model_for_style("formal").model, "base-model")
        self.assertEqual(captions.model_for_style("sarcastic").temperature, 0.5)
        self.assertEqual(captions.model_for_style("sarcastic").model, "base-model")
        self.assertEqual(captions.model_for_style("humorous_tech").model, "other-model")
        self.assertEqual(captions.model_for_style("humorous_tech").temperature, 0.5)
        self.assertEqual(captions.model_for_style("humorous_non_tech").temperature, 0.5)
        self.assertEqual(captions.model_for_style("humorous_non_tech").model, "base-model")


class AggregateTests(unittest.TestCase):
    def test_nearest_rank_statistics(self) -> None:
        self.assertEqual(describe([3.0, 1.0, 2.0, 4.0, 100.0]),
                         {"n": 5, "mean": 22.0, "median": 3.0, "p95": 100.0, "max": 100.0})
        self.assertEqual(describe(float(v) for v in range(1, 21))["p95"], 19.0)
        self.assertIsNone(describe([]))

    def test_failures_without_measurements_are_not_zeros(self) -> None:
        metrics = {"fetch_s": 1.0, "preprocess_s": 2.0, "total_s": 3.0, "sampled_count": 4,
                   "post_pruned_count": 4, "image_count": 1, "selected_frames": 4}
        records = [
            {"task_id": "a", "status": "ok", "failed_stage": None, "metrics": metrics},
            {"task_id": "b", "status": "failed", "failed_stage": "fetch"},
            {"task_id": "c", "status": "failed", "failed_stage": "input"},
        ]
        summary = summarize(records, wall_s=2.0, timings=("fetch_s", "preprocess_s", "total_s"))
        self.assertEqual((summary["tasks"], summary["with_metrics"], summary["without_metrics"]), (3, 1, 2))
        self.assertEqual(summary["timings_s"]["total_s"]["n"], 1)
        self.assertEqual(summary["timings_s"]["total_s"]["median"], 3.0)
        self.assertEqual(summary["failed_stage"], {"fetch": 1, "input": 1})
        self.assertEqual(summary["throughput"]["tasks_per_s"], 1.5)
        self.assertEqual(summary["throughput"]["measured_tasks_per_s"], 0.5)

    def test_error_category_drops_the_detail(self) -> None:
        self.assertEqual(error_category("DownloadError: HTTP 403 for https://x/y?token=t"), "DownloadError")
        self.assertEqual(
            error_category("No caption client configured for style 'SECRET_STYLE_NAME'"),
            "No caption client configured for style",
        )
        self.assertEqual(
            error_category("No caption client configured for style 'https://example.test/v.mp4?token=FAKE'"),
            "No caption client configured for style",
        )
        self.assertIsNone(error_category(None))

    def test_full_record_redacts_unknown_styles_for_ok_and_failed_captions(self) -> None:
        url_style = "https://example.test/v.mp4?token=FAKE"
        bare_style = "SECRET_STYLE_NAME"
        outcome = TaskOutcome(
            result=VideoResult.from_captions(
                "v1",
                [
                    CaptionResult(style="formal", text="hello"),
                    CaptionResult(style=url_style, text="custom caption"),
                    CaptionResult(
                        style=bare_style,
                        error=f"No caption client configured for style '{bare_style}'",
                    ),
                ],
            )
        )
        for include in (False, True):
            with self.subTest(include_captions=include):
                record = full_record(outcome, include_captions=include)
                dumped = json.dumps(record)
                for needle in (url_style, "example.test", "FAKE", "https", bare_style):
                    self.assertNotIn(needle, dumped)
                self.assertEqual([c["style"] for c in record["captions"]], ["formal", UNKNOWN_STYLE, UNKNOWN_STYLE])
                self.assertEqual("text" in record["captions"][1], include)
                self.assertEqual(record["captions"][2]["error"], "No caption client configured for style")

    def test_overall_summary_uses_unrounded_wall_time(self) -> None:
        tasks = [InvalidTask(index=0, task_id="#0", error="bad url")]
        config = PipelineConfig()
        ticks = iter([10.0, 10.00002, 20.0, 20.00002, 30.0, 30.00002])
        fake_time = SimpleNamespace(perf_counter=lambda: next(ticks))
        with tempfile.TemporaryDirectory() as tmp, patch("benchmarks.runner.time", fake_time):
            videos_dir = Path(tmp)
            single = asyncio.run(
                run_once(config, tasks, stage="preprocess", videos_dir=videos_dir, download=False)
            )
            report = asyncio.run(
                run_benchmark(
                    {"sequential": config},
                    tasks,
                    stage="preprocess",
                    runs=2,
                    videos_dir=videos_dir,
                    download=False,
                )
            )
        self.assertEqual(set(single), {"wall_s", "summary", "tasks"})
        self.assertEqual(single["wall_s"], 0.0)
        self.assertEqual(single["summary"]["throughput"]["tasks_per_s"], 50000.0)
        mode_data = report["modes"]["sequential"]
        for run in mode_data["runs"]:
            self.assertEqual(set(run), {"run", "wall_s", "summary", "tasks"})
            self.assertEqual(run["wall_s"], 0.0)
        self.assertEqual(mode_data["overall"]["wall_s"], 0.0)
        self.assertEqual(mode_data["overall"]["throughput"]["tasks_per_s"], 50000.0)


class PublicBoundaryTests(unittest.TestCase):
    ALLOWED = {
        "video_captioning.config",
        "video_captioning.inference",
        "video_captioning.pipeline",
        "video_captioning.storage",
        "video_captioning.cli_logging",
    }

    def test_benchmarks_import_only_public_modules(self) -> None:
        for path in sorted((REPO / "benchmarks").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                for name in names:
                    if name.startswith("video_captioning"):
                        with self.subTest(file=path.name, module=name):
                            self.assertIn(name, self.ALLOWED)

    def test_benchmarks_are_not_part_of_the_package(self) -> None:
        self.assertIsNone(importlib.util.find_spec("video_captioning.benchmarks"))
        scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
        self.assertEqual(scripts, {"video-caption": "video_captioning.cli:cli"})
        find = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual((find["where"], find["include"]), (["src"], ["video_captioning*"]))

    def test_importing_report_does_not_import_openai_or_httpx(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, benchmarks.report; "
                "leaked = sorted({'openai', 'httpx'} & set(sys.modules)); "
                "assert not leaked, f'unexpectedly imported: {leaked}'",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


class FakeClient:
    """Answers the analysis request with valid JSON and captions with a marker text."""

    def __init__(self, **_settings) -> None:
        self.closed = False

    async def chat(self, messages, **_kwargs) -> str:
        if any(isinstance(m.get("content"), list) for m in messages):
            return json.dumps({"global_scene_setting": "a test pattern", "events": [{"order": 1}]})
        return "CAPTION_TEXT_MARKER"

    async def aclose(self) -> None:
        self.closed = True


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class SmokeTests(unittest.TestCase):
    """Real synthetic video, both modes, two runs, the read-only fallback forced."""

    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.videos = root / "videos"
        self.videos.mkdir()
        self.tmp = root / "private-tmp"
        self.tmp.mkdir()
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.videos / "clip.mp4")],
            check=True,
        )
        (self.videos / "bad.mp4").write_bytes(b"not a video")
        self.tasks = [
            VideoTask(task_id="clip", video_url=SECRET_URL.format("clip"), styles=["formal"]),
            VideoTask(task_id="bad", video_url=SECRET_URL.format("bad"), styles=["formal"]),
            VideoTask(task_id="missing", video_url=SECRET_URL.format("missing"), styles=["formal"]),
            InvalidTask(index=3, task_id="#3", error="video_url: must be an absolute http(s) URL"),
        ]
        self.copies: list[Path] = []
        self._force_read_only_fallback()

    def _force_read_only_fallback(self) -> None:
        """EROFS for the link and for a copy next to the video: copies go to ``self.tmp``."""
        real_copy = snapshot_module.private_copy

        def copy(source: int, target: Path) -> None:
            if target.parent == self.videos:
                raise OSError(errno.EROFS, "Read-only file system")
            self.copies.append(target)
            real_copy(source, target)

        self.enterContext(patch.object(snapshot_module.os, "link",
                                       side_effect=OSError(errno.EROFS, "Read-only file system")))
        self.enterContext(patch.object(snapshot_module, "private_copy", copy))
        self.enterContext(patch.object(snapshot_module.tempfile, "tempdir", str(self.tmp)))

    def _run(self, stage: str, **kwargs) -> dict:
        config = benchmark_config(PipelineConfig(), sampling="gaussian",
                                  overrides=["preprocessing.sampling.max_frames=6"])
        return asyncio.run(run_benchmark(
            mode_configs(config, ("sequential", "parallel")), self.tasks, stage=stage, runs=2,
            videos_dir=self.videos, download=False, **kwargs,
        ))

    def assert_clean(self, report: dict, *, captions: bool = False) -> None:
        self.assertEqual(sorted(p.name for p in self.videos.iterdir()), ["bad.mp4", "clip.mp4"])
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertEqual(len(self.copies), 2 * 2 * 2)  # clip and bad, 2 runs, 2 modes
        dumped = json.dumps(report)
        for needle in ("SIGNATURE_SECRET", "cdn.private.test", "https://", str(self.videos), str(self.tmp),
                       ".read-", "video-read-", '"path"', "video_url", "Expected video not found"):
            self.assertNotIn(needle, dumped)
        self.assertEqual("CAPTION_TEXT_MARKER" in dumped, captions)

    def assert_outcomes(self, report: dict, ok: str) -> None:
        for mode in ("sequential", "parallel"):
            data = report["modes"][mode]
            self.assertEqual([run["run"] for run in data["runs"]], [1, 2])
            for run in data["runs"]:
                by_id = {r["task_id"]: r for r in run["tasks"]}
                self.assertEqual(
                    {k: (r["status"], r["failed_stage"]) for k, r in by_id.items()},
                    {"clip": (ok, None), "bad": ("failed", "preprocess"),
                     "missing": ("failed", "fetch"), "#3": ("failed", "input")},
                )
                self.assertIn("metrics", by_id["clip"])
                self.assertTrue(all("metrics" not in by_id[k] for k in ("bad", "missing", "#3")))
            overall = data["overall"]
            self.assertEqual((overall["tasks"], overall["with_metrics"]), (8, 2))
            self.assertEqual(overall["timings_s"]["total_s"]["n"], 2)
        self.assertEqual(report["modes"]["sequential"]["settings"]["execution"], SEQUENTIAL_EXECUTION)
        self.assertEqual(report["modes"]["sequential"]["settings"]["preprocessing"],
                         report["modes"]["parallel"]["settings"]["preprocessing"])

    def test_preprocessing_only_needs_no_client_and_cleans_up(self) -> None:
        with patch("video_captioning.inference.create_async_chat_client",
                   side_effect=AssertionError("no client may be created")):
            report = self._run("preprocess")
        self.assertEqual(report["stage"], "preprocess")
        self.assertNotIn("inference", report["modes"]["parallel"]["settings"])
        self.assert_outcomes(report, ok="ok")
        self.assert_clean(report)

    def test_full_run_on_fake_clients_hides_captions_by_default(self) -> None:
        for include in (False, True):
            with self.subTest(include_captions=include):
                self.copies.clear()
                report = self._run("full", client_factory=FakeClient, include_captions=include)
                self.assert_outcomes(report, ok="success")
                clip = report["modes"]["parallel"]["runs"][0]["tasks"][0]
                self.assertEqual(clip["captions"][0]["chars"], len("CAPTION_TEXT_MARKER"))
                self.assertIn("analysis_s", clip["metrics"])
                self.assert_clean(report, captions=include)

    def test_unknown_styles_are_redacted_in_full_reports(self) -> None:
        url_style = "https://example.test/v.mp4?token=FAKE"
        bare_style = "SECRET_STYLE_NAME"
        forbidden = (url_style, "example.test", "token=FAKE", "FAKE", "https", bare_style)
        config = benchmark_config(
            PipelineConfig(),
            sampling="gaussian",
            overrides=["preprocessing.sampling.max_frames=6"],
        )
        configs = mode_configs(config, ("sequential",))

        standalone_tasks = [
            VideoTask(task_id="url-only", video_url=SECRET_URL.format("clip"), styles=[url_style]),
            VideoTask(task_id="bare-only", video_url=SECRET_URL.format("clip"), styles=[bare_style]),
        ]
        mixed_tasks = [
            VideoTask(
                task_id="clip",
                video_url=SECRET_URL.format("clip"),
                styles=["formal", url_style, bare_style],
            ),
            VideoTask(
                task_id="only-unknown",
                video_url=SECRET_URL.format("clip"),
                styles=[url_style, bare_style],
            ),
        ]

        for include in (False, True):
            for label, batch in (("standalone", standalone_tasks), ("mixed", mixed_tasks)):
                with self.subTest(case=label, include_captions=include):
                    self.copies.clear()
                    report = asyncio.run(
                        run_benchmark(
                            configs,
                            batch,
                            stage="full",
                            runs=1,
                            videos_dir=self.videos,
                            download=False,
                            include_captions=include,
                            client_factory=FakeClient,
                        )
                    )
                    dumped = json.dumps(report)
                    for needle in forbidden:
                        self.assertNotIn(needle, dumped)

                    records = {
                        r["task_id"]: r for r in report["modes"]["sequential"]["runs"][0]["tasks"]
                    }
                    if label == "standalone":
                        for task_id in ("url-only", "bare-only"):
                            self.assertEqual(
                                records[task_id]["captions"],
                                [
                                    {
                                        "style": UNKNOWN_STYLE,
                                        "ok": False,
                                        "error": "No caption client configured for styles",
                                    }
                                ],
                            )
                    else:
                        clip_captions = records["clip"]["captions"]
                        self.assertEqual(clip_captions[0]["style"], "formal")
                        self.assertTrue(clip_captions[0]["ok"])
                        self.assertEqual(
                            clip_captions[1:],
                            [
                                {
                                    "style": UNKNOWN_STYLE,
                                    "ok": False,
                                    "error": "No caption client configured for style",
                                },
                                {
                                    "style": UNKNOWN_STYLE,
                                    "ok": False,
                                    "error": "No caption client configured for style",
                                },
                            ],
                        )
                        self.assertEqual(
                            [c["style"] for c in records["only-unknown"]["captions"]],
                            [UNKNOWN_STYLE, UNKNOWN_STYLE],
                        )

    def test_command_line_writes_a_report_and_show_reads_it(self) -> None:
        tasks = self.videos.parent / "tasks.json"
        tasks.write_text(json.dumps([{"task_id": "clip", "video_url": SECRET_URL.format("clip")}]))
        out = self.videos.parent / "reports"
        with redirect_stdout(StringIO()) as printed:
            code = run_cli.main(["--tasks", str(tasks), "--videos-dir", str(self.videos), "--skip-download",
                                 "--mode", "sequential", "--sampling", "proportional",
                                 "--set", "preprocessing.sampling.max_frames=4", "--output-dir", str(out)])
        self.assertEqual(code, 0)
        [report_path] = out.glob("bench_preprocess_proportional_sequential_*.json")
        self.assertIn("[sequential] sampling=adaptive/proportional", printed.getvalue())
        report = json.loads(report_path.read_text())
        self.assertEqual(list(report["modes"]), ["sequential"])
        with redirect_stdout(StringIO()) as shown:
            self.assertEqual(show.main([str(report_path), "--task", "clip"]), 0)
        self.assertIn('"task_id": "clip"', shown.getvalue())
        with redirect_stdout(StringIO()):
            self.assertEqual(show.main([str(report_path), "--task", "nope"]), 1)


class CommandLineErrorTests(unittest.TestCase):
    def test_invalid_arguments_and_overrides_are_rejected(self) -> None:
        with redirect_stdout(StringIO()), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
            run_cli.parse_args(["--include-captions"])
        for bad, expected in (
            ("preprocessing.reading.max_dim=1", "max_dim"),
            ("preprocessing.sampling.allocation=gaussian", "allocation"),
            ("preprocessing.sampling=bad", "sampling"),
            ("preprocessing.sampling=null", "sampling"),
        ):
            with self.subTest(override=bad), patch("sys.stderr", StringIO()) as err:
                self.assertEqual(run_cli.main(["--set", bad]), 2)
                self.assertIn(expected, err.getvalue())

    def test_report_filenames_do_not_collide_under_frozen_clock(self) -> None:
        fixed = datetime(2026, 12, 16, 1, 2, 3, tzinfo=UTC)
        frozen_clock = SimpleNamespace(now=lambda tz=None: fixed)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = root / "tasks.json"
            tasks.write_text("[]", encoding="utf-8")
            videos = root / "videos"
            videos.mkdir()

            diff_out = root / "diff-modes"
            with patch.object(run_cli, "datetime", frozen_clock), redirect_stdout(StringIO()):
                for mode in ("sequential", "parallel"):
                    code = run_cli.main(
                        [
                            "--tasks", str(tasks),
                            "--videos-dir", str(videos),
                            "--skip-download",
                            "--mode", mode,
                            "--output-dir", str(diff_out),
                        ]
                    )
                    self.assertEqual(code, 0)
            self.assertEqual(
                sorted(p.name for p in diff_out.glob("*.json")),
                [
                    "bench_preprocess_config_parallel_20261216_010203.json",
                    "bench_preprocess_config_sequential_20261216_010203.json",
                ],
            )

            same_out = root / "same-mode"
            with patch.object(run_cli, "datetime", frozen_clock), redirect_stdout(StringIO()):
                for _ in range(2):
                    code = run_cli.main(
                        [
                            "--tasks", str(tasks),
                            "--videos-dir", str(videos),
                            "--skip-download",
                            "--mode", "sequential",
                            "--output-dir", str(same_out),
                        ]
                    )
                    self.assertEqual(code, 0)
            self.assertEqual(
                sorted(p.name for p in same_out.glob("*.json")),
                [
                    "bench_preprocess_config_sequential_20261216_010203.json",
                    "bench_preprocess_config_sequential_20261216_010203_2.json",
                ],
            )


if __name__ == "__main__":
    unittest.main()

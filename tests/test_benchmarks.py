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
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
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
from benchmarks.report import describe, error_category, summarize
from benchmarks.runner import run_benchmark
from video_captioning.config import PipelineConfig
from video_captioning.pipeline import InvalidTask, VideoTask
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
        for bad in ("preprocessing.sampling.max_frames=0", "preprocessing.unknown=1", "no-equals",
                    "preprocessing.sampling.max_frames=null"):
            with self.subTest(override=bad), self.assertRaises(BenchmarkConfigError):
                benchmark_config(_base(), overrides=[bad])  # null: proportional needs a limit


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
        self.assertIsNone(error_category(None))


class PublicBoundaryTests(unittest.TestCase):
    ALLOWED = {"video_captioning.config", "video_captioning.pipeline", "video_captioning.storage",
               "video_captioning.cli_logging"}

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
        self.assertEqual(scripts, {"run": "video_captioning.cli:cli"})
        find = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual((find["where"], find["include"]), (["src"], ["video_captioning*"]))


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

    def test_command_line_writes_a_report_and_show_reads_it(self) -> None:
        tasks = self.videos.parent / "tasks.json"
        tasks.write_text(json.dumps([{"task_id": "clip", "video_url": SECRET_URL.format("clip")}]))
        out = self.videos.parent / "reports"
        with redirect_stdout(StringIO()) as printed:
            code = run_cli.main(["--tasks", str(tasks), "--videos-dir", str(self.videos), "--skip-download",
                                 "--mode", "sequential", "--sampling", "proportional",
                                 "--set", "preprocessing.sampling.max_frames=4", "--output-dir", str(out)])
        self.assertEqual(code, 0)
        [report_path] = out.glob("bench_preprocess_proportional_*.json")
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
        with patch("sys.stderr", StringIO()) as err:
            self.assertEqual(run_cli.main(["--set", "preprocessing.reading.max_dim=1"]), 2)
        self.assertIn("max_dim", err.getvalue())


if __name__ == "__main__":
    unittest.main()

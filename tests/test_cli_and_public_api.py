"""Tests for the top-level ``video_captioning`` public API and ``video-caption`` Typer CLI.

Runs completely offline with no API keys and verifies that importing the library,
importing the CLI, and running offline subcommands (``--help``, ``config validate``,
``preprocess``) never import ``openai``/``httpx`` or configure ``structlog``/``logging``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
import numpy as np
from typer.testing import CliRunner

import video_captioning
from video_captioning import (
    CaptionResult,
    ConcurrencyConfig,
    ConfigError,
    InvalidTask,
    Pipeline,
    PipelineConfig,
    PreprocessedVideo,
    PreprocessMetrics,
    PreprocessOutcome,
    PreprocessingConfig,
    PreprocessingError,
    TaskMetrics,
    TaskOutcome,
    TaskStatus,
    VideoMetadata,
    VideoProcessor,
    VideoResult,
    VideoStore,
    VideoTask,
    load_pipeline_config,
    read_tasks,
    write_results,
)
from video_captioning import cli as cli_module

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))

EXPECTED_PUBLIC_EXPORTS = {
    "Pipeline",
    "PipelineConfig",
    "ConcurrencyConfig",
    "ConfigError",
    "load_pipeline_config",
    "VideoTask",
    "InvalidTask",
    "VideoResult",
    "CaptionResult",
    "TaskStatus",
    "TaskOutcome",
    "PreprocessOutcome",
    "TaskMetrics",
    "PreprocessMetrics",
    "VideoMetadata",
    "PreprocessingConfig",
    "VideoProcessor",
    "PreprocessedVideo",
    "PreprocessingError",
    "read_tasks",
    "write_results",
    "VideoStore",
}


def _run_python(code: str, **extra_env: str) -> subprocess.CompletedProcess[str]:
    base_env = {"PATH": os.environ.get("PATH", "")}
    if "PYTHONPATH" in os.environ:
        base_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={**base_env, **extra_env},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )


def _write_synthetic_video(path: Path, *, fps: int = 10, frames: int = 20) -> None:
    width, height = 160, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise unittest.SkipTest("OpenCV cannot write mp4v files in this environment")
    try:
        for index in range(frames):
            level = 50 if index < frames // 2 else 210
            frame = np.full((height, width, 3), level, dtype=np.uint8)
            offset = (index * 6) % (width - 30)
            frame[40:80, offset : offset + 30] = (0, 200, 255)
            writer.write(frame)
    finally:
        writer.release()


class PublicApiTests(unittest.TestCase):
    def test_top_level_exports_match_contract(self) -> None:
        self.assertEqual(set(video_captioning.__all__), EXPECTED_PUBLIC_EXPORTS)
        self.assertEqual(len(video_captioning.__all__), len(EXPECTED_PUBLIC_EXPORTS))
        bound = {
            "Pipeline": Pipeline,
            "PipelineConfig": PipelineConfig,
            "ConcurrencyConfig": ConcurrencyConfig,
            "ConfigError": ConfigError,
            "load_pipeline_config": load_pipeline_config,
            "VideoTask": VideoTask,
            "InvalidTask": InvalidTask,
            "VideoResult": VideoResult,
            "CaptionResult": CaptionResult,
            "TaskStatus": TaskStatus,
            "TaskOutcome": TaskOutcome,
            "PreprocessOutcome": PreprocessOutcome,
            "TaskMetrics": TaskMetrics,
            "PreprocessMetrics": PreprocessMetrics,
            "VideoMetadata": VideoMetadata,
            "PreprocessingConfig": PreprocessingConfig,
            "VideoProcessor": VideoProcessor,
            "PreprocessedVideo": PreprocessedVideo,
            "PreprocessingError": PreprocessingError,
            "read_tasks": read_tasks,
            "write_results": write_results,
            "VideoStore": VideoStore,
        }
        for name, expected in bound.items():
            with self.subTest(symbol=name):
                self.assertIs(getattr(video_captioning, name), expected)
                self.assertIsNotNone(expected)

    def test_top_level_and_cli_imports_have_zero_sdk_or_logging_side_effects(self) -> None:
        code = """
import json, logging, structlog, sys
def logging_snapshot():
    root = logging.getLogger()
    return [root.level, len(root.handlers)] + [
        logging.getLogger(name).level for name in ("httpx", "httpcore", "openai")
    ]
before = logging_snapshot()
import video_captioning
from video_captioning import *
import video_captioning.cli
print(json.dumps({
    "logging_unchanged": before == logging_snapshot(),
    "structlog_configured": structlog.is_configured(),
    "openai_imported": "openai" in sys.modules,
    "httpx_imported": "httpx" in sys.modules,
    "exported_count": len(video_captioning.__all__),
}))
"""
        expected = {
            "logging_unchanged": True,
            "structlog_configured": False,
            "openai_imported": False,
            "httpx_imported": False,
            "exported_count": len(EXPECTED_PUBLIC_EXPORTS),
        }
        for env in ({}, {"OPENAI_LOG": "debug"}):
            with self.subTest(env=env):
                output = json.loads(_run_python(code, **env).stdout)
                self.assertEqual(output, expected)


class PackageMetadataAndCleanupTests(unittest.TestCase):
    def test_pyproject_metadata_dependencies_and_packaging(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = pyproject["project"]
        self.assertEqual(project["name"], "video-captioning")
        self.assertEqual(project["scripts"], {"video-caption": "video_captioning.cli:cli"})
        deps = project["dependencies"]
        self.assertTrue(any(dep.startswith("typer>=") for dep in deps), deps)
        self.assertFalse(any(dep.startswith("fire") for dep in deps), deps)

        find_cfg = pyproject["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual(find_cfg["where"], ["src"])
        self.assertEqual(find_cfg["include"], ["video_captioning*"])

    def test_fire_and_legacy_launchers_are_absent(self) -> None:
        self.assertIsNone(importlib.util.find_spec("fire"))
        for removed in (
            REPO_ROOT / "src" / "main.py",
            REPO_ROOT / "src" / "preprocessing",
            REPO_ROOT / "src" / "preprocessing" / "preprocessing.py",
            REPO_ROOT / "src" / "video_captioning" / "preprocessing" / "__main__.py",
            REPO_ROOT / "src" / "video_captioning" / "cli.py",
        ):
            with self.subTest(removed=str(removed.relative_to(REPO_ROOT))):
                self.assertFalse(removed.exists())

        self.assertTrue((REPO_ROOT / "src" / "video_captioning" / "cli" / "__init__.py").is_file())
        self.assertTrue((REPO_ROOT / "src" / "video_captioning" / "cli_logging.py").is_file())

        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn('CMD ["video-caption", "run"]', dockerfile)
        self.assertNotIn('CMD ["python", "-m", "video_captioning"]', dockerfile)


class CliHelpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_help_and_no_args_is_help_never_configure_logging(self) -> None:
        with patch("video_captioning.cli.configure_cli_logging") as mock_log:
            root_help = self.runner.invoke(cli_module.app, ["--help"])
            self.assertEqual(root_help.exit_code, 0)
            for subcommand in ("run", "preprocess", "config"):
                self.assertIn(subcommand, root_help.stdout)

            root_no_args = self.runner.invoke(cli_module.app, [])
            self.assertIn("Usage:", root_no_args.stdout)
            self.assertIn("run", root_no_args.stdout)

            run_help = self.runner.invoke(cli_module.app, ["run", "--help"])
            self.assertEqual(run_help.exit_code, 0)
            for option in ("--config", "--tasks", "--output", "--videos-dir", "--skip-download"):
                self.assertIn(option, run_help.stdout)

            prep_help = self.runner.invoke(cli_module.app, ["preprocess", "--help"])
            self.assertEqual(prep_help.exit_code, 0)
            for option in ("--config", "--method", "--upload-mode", "--max-frames"):
                self.assertIn(option, prep_help.stdout)

            cfg_help = self.runner.invoke(cli_module.app, ["config", "--help"])
            self.assertEqual(cfg_help.exit_code, 0)
            self.assertIn("validate", cfg_help.stdout)

            cfg_no_args = self.runner.invoke(cli_module.app, ["config"])
            self.assertIn("Usage:", cfg_no_args.stdout)
            self.assertIn("validate", cfg_no_args.stdout)

            val_help = self.runner.invoke(cli_module.app, ["config", "validate", "--help"])
            self.assertEqual(val_help.exit_code, 0)

            mock_log.assert_not_called()

    def test_python_module_and_console_script_entrypoint_help(self) -> None:
        module_proc = subprocess.run(
            [sys.executable, "-m", "video_captioning", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(module_proc.returncode, 0, module_proc.stderr or module_proc.stdout)
        self.assertIn("python -m video_captioning", module_proc.stdout)
        for subcommand in ("run", "preprocess", "config"):
            self.assertIn(subcommand, module_proc.stdout)

        script = Path(sys.executable).with_name("video-caption")
        script_proc = subprocess.run(
            [str(script), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(script_proc.returncode, 0, script_proc.stderr or script_proc.stdout)
        self.assertIn("video-caption", script_proc.stdout)


class ConfigValidateCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True))

    def test_validate_explicit_and_default_valid_configs(self) -> None:
        example_cfg = REPO_ROOT / "config" / "pipeline.example.yaml"
        with patch("video_captioning.cli.configure_cli_logging") as mock_log:
            result = self.runner.invoke(cli_module.app, ["config", "validate", str(example_cfg)])
            mock_log.assert_not_called()
        self.assertEqual(result.exit_code, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("Valid config:", result.stdout)
        self.assertIn(str(example_cfg.resolve()), result.stdout)

        # Omitting PATH resolves default config via resolve_config_path(None, _project_root()).
        (self.tmp / "config").mkdir()
        default_cfg = self.tmp / "config" / "pipeline.yaml"
        default_cfg.write_text("preprocessing:\n  encoding:\n    upload_mode: frames\n", encoding="utf-8")
        with (
            chdir(self.tmp),
            patch("video_captioning.cli._project_root", return_value=self.tmp),
            patch("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", self.tmp / "absent.yaml"),
        ):
            default_result = self.runner.invoke(cli_module.app, ["config", "validate"])
        self.assertEqual(default_result.exit_code, 0, default_result.stderr)
        self.assertIn(str(default_cfg.resolve()), default_result.stdout)
        self.assertIn("upload_mode=frames", default_result.stdout)

    def test_validate_invalid_and_missing_configs_exit_code_2(self) -> None:
        bad_schema = self.tmp / "bad_schema.yaml"
        bad_schema.write_text("preprocessing:\n  sampling:\n    max_frames: 0\n", encoding="utf-8")
        bad_yaml = self.tmp / "bad_syntax.yaml"
        bad_yaml.write_text("preprocessing: [\n", encoding="utf-8")

        for path, expected in (
            (bad_schema, "max_frames"),
            (bad_yaml, "Invalid YAML"),
            (self.tmp / "missing.yaml", "Pipeline config not found"),
        ):
            with self.subTest(path=path.name):
                result = self.runner.invoke(cli_module.app, ["config", "validate", str(path)])
                self.assertEqual(result.exit_code, 2)
                self.assertIn("error:", result.stderr)
                self.assertIn(expected, result.stderr)

        # Missing default config when PATH is omitted also exits 2 cleanly.
        empty_root = self.tmp / "empty_root"
        empty_root.mkdir()
        with (
            chdir(empty_root),
            patch("video_captioning.cli._project_root", return_value=empty_root),
            patch("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", empty_root / "absent.yaml"),
        ):
            missing_default = self.runner.invoke(cli_module.app, ["config", "validate"])
        self.assertEqual(missing_default.exit_code, 2)
        self.assertIn("Pipeline config not found", missing_default.stderr)

    def test_validate_non_utf8_binary_and_directory_fail_cleanly(self) -> None:
        binary_yaml = self.tmp / "binary.yaml"
        binary_yaml.write_bytes(b"\xff\xfe\x00bad")
        with self.assertRaises(ConfigError):
            PipelineConfig.from_yaml(binary_yaml)
        binary_res = self.runner.invoke(cli_module.app, ["config", "validate", str(binary_yaml)])
        self.assertEqual(binary_res.exit_code, 2)
        self.assertIn("error:", binary_res.stderr)
        self.assertNotIn("Traceback", binary_res.stderr + binary_res.stdout)

        cfg_dir = self.tmp / "dir.yaml"
        cfg_dir.mkdir()
        dir_res = self.runner.invoke(cli_module.app, ["config", "validate", str(cfg_dir)])
        self.assertEqual(dir_res.exit_code, 2)
        self.assertIn("directory", dir_res.stderr)

    def test_load_pipeline_config_accepts_str_path(self) -> None:
        with chdir(REPO_ROOT):
            cfg = load_pipeline_config("config/pipeline.example.yaml")
        self.assertEqual(cfg.preprocessing.encoding.upload_mode, "grid")

    def test_validate_does_not_import_openai_or_httpx_in_clean_process(self) -> None:
        code = """
import json, structlog, sys
from typer.testing import CliRunner
from video_captioning.cli import app
res = CliRunner().invoke(app, ["config", "validate", "config/pipeline.example.yaml"])
assert res.exit_code == 0, res.stderr
print(json.dumps({
    "sdk": sorted({"openai", "httpx"} & set(sys.modules)),
    "structlog": structlog.is_configured(),
}))
"""
        out = json.loads(_run_python(code).stdout)
        self.assertEqual(out, {"sdk": [], "structlog": False})


class PreprocessCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls._tmp.name) / "synthetic.mp4"
        _write_synthetic_video(cls.video)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self.runner = CliRunner()
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True))

    def test_preprocess_synthetic_video_offline(self) -> None:
        with patch("video_captioning.cli.configure_cli_logging") as mock_log:
            grid_res = self.runner.invoke(
                cli_module.app,
                [
                    "preprocess",
                    str(self.video),
                    "--method", "uniform",
                    "--upload-mode", "grid",
                    "--max-frames", "4",
                ],
            )
            mock_log.assert_not_called()

        self.assertEqual(grid_res.exit_code, 0, grid_res.stderr)
        summary_line = grid_res.stdout.strip().splitlines()[-1]
        self.assertIn("frames ->", summary_line)
        self.assertIn("1 grids / 0 frames", summary_line)
        self.assertIn("duration=2.0s", summary_line)
        self.assertIn("size=160x120", summary_line)

        frames_res = self.runner.invoke(
            cli_module.app,
            [
                "preprocess",
                str(self.video),
                "--method", "uniform",
                "--upload-mode", "frames",
                "--max-frames", "3",
            ],
        )
        self.assertEqual(frames_res.exit_code, 0, frames_res.stderr)
        self.assertIn("0 grids /", frames_res.stdout.strip().splitlines()[-1])

        if HAS_FFMPEG:
            adaptive_res = self.runner.invoke(
                cli_module.app,
                [
                    "preprocess",
                    str(self.video),
                    "--config", str(REPO_ROOT / "config" / "pipeline.example.yaml"),
                    "--max-frames", "4",
                ],
            )
            self.assertEqual(adaptive_res.exit_code, 0, adaptive_res.stderr)
            self.assertIn("size=160x120", adaptive_res.stdout.strip().splitlines()[-1])

    def test_preprocess_missing_corrupt_and_bad_config_fail_cleanly(self) -> None:
        missing = self.runner.invoke(
            cli_module.app,
            ["preprocess", str(self.work / "missing.mp4"), "--method", "uniform"],
        )
        self.assertNotEqual(missing.exit_code, 0)
        self.assertIn("Video file not found", missing.stderr)

        corrupt_path = self.work / "corrupt.mp4"
        corrupt_path.write_bytes(b"not a valid video stream")
        corrupt = self.runner.invoke(
            cli_module.app,
            ["preprocess", str(corrupt_path), "--method", "uniform"],
        )
        self.assertNotEqual(corrupt.exit_code, 0)
        self.assertIn("error:", corrupt.stderr)

        bad_cfg = self.runner.invoke(
            cli_module.app,
            ["preprocess", str(self.video), "--config", str(self.work / "no.yaml")],
        )
        self.assertEqual(bad_cfg.exit_code, 2)
        self.assertIn("Pipeline config not found", bad_cfg.stderr)

        bad_max_frames = self.runner.invoke(
            cli_module.app,
            ["preprocess", str(self.video), "--method", "uniform", "--max-frames", "0"],
        )
        self.assertEqual(bad_max_frames.exit_code, 2)
        self.assertIn("max_frames", bad_max_frames.stderr)
        self.assertNotIn("errors.pydantic.dev", bad_max_frames.stderr)

    def test_preprocess_does_not_import_openai_or_httpx_in_clean_process(self) -> None:
        code = f"""
import json, structlog, sys
from typer.testing import CliRunner
from video_captioning.cli import app
res = CliRunner().invoke(
    app,
    ["preprocess", {str(self.video)!r}, "--method", "uniform", "--max-frames", "2"],
)
assert res.exit_code == 0, res.stderr
print(json.dumps({{
    "sdk": sorted({{"openai", "httpx"}} & set(sys.modules)),
    "structlog": structlog.is_configured(),
}}))
"""
        out = json.loads(_run_python(code).stdout)
        self.assertEqual(out, {"sdk": [], "structlog": False})


class RunCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config_path = self.tmp / "pipeline.yaml"
        self.config_path.write_text("{}\n", encoding="utf-8")
        self.tasks_path = self.tmp / "tasks.json"
        self.tasks_path.write_text(
            json.dumps([{"task_id": "v1", "video_url": "https://example.test/v1.mp4", "styles": ["formal"]}]),
            encoding="utf-8",
        )
        self.output_path = self.tmp / "out" / "results.json"
        self.videos_dir = self.tmp / "videos"

    def _mock_pipeline(self, results: list[VideoResult]) -> MagicMock:
        pipeline = MagicMock()
        pipeline.run = AsyncMock(return_value=results)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=pipeline)
        cm.__aexit__ = AsyncMock(return_value=None)
        return cm

    def test_run_executes_pipeline_writes_output_and_configures_logging(self) -> None:
        expected_results = [
            VideoResult(
                task_id="v1",
                status="success",
                captions=[CaptionResult(style="formal", text="generated caption")],
            )
        ]
        cm = self._mock_pipeline(expected_results)

        with (
            patch("video_captioning.cli.configure_cli_logging") as mock_log,
            patch("video_captioning.cli.main.Pipeline.from_config", return_value=cm) as mock_from_cfg,
        ):
            result = self.runner.invoke(
                cli_module.app,
                [
                    "run",
                    "--config", str(self.config_path),
                    "--tasks", str(self.tasks_path),
                    "--output", str(self.output_path),
                    "--videos-dir", str(self.videos_dir),
                    "--skip-download",
                ],
            )

        self.assertEqual(result.exit_code, 0, result.stderr or result.stdout)
        mock_log.assert_called_once_with()
        mock_from_cfg.assert_called_once()
        _, kwargs = mock_from_cfg.call_args
        self.assertEqual(kwargs["videos_dir"], self.videos_dir)
        self.assertFalse(kwargs["download"])

        written = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(
            written,
            [
                {
                    "task_id": "v1",
                    "status": "success",
                    "captions": [{"style": "formal", "text": "generated caption"}],
                }
            ],
        )

    def test_run_error_exit_codes_and_typed_run_pipeline_exceptions(self) -> None:
        # 1. Missing config -> exit 2 on CLI; ConfigError from run_pipeline.
        missing_cfg = self.tmp / "missing.yaml"
        with patch("video_captioning.cli.configure_cli_logging"):
            res_cfg = self.runner.invoke(cli_module.app, ["run", "--config", str(missing_cfg)])
        self.assertEqual(res_cfg.exit_code, 2)
        self.assertIn("Pipeline config not found", res_cfg.stderr)
        with self.assertRaises(ConfigError):
            cli_module.run_pipeline(config=missing_cfg)

        # 2. Missing tasks file -> exit 2 on CLI; FileNotFoundError from run_pipeline.
        missing_tasks = self.tmp / "missing_tasks.json"
        with patch("video_captioning.cli.configure_cli_logging"):
            res_tasks = self.runner.invoke(
                cli_module.app,
                ["run", "--config", str(self.config_path), "--tasks", str(missing_tasks)],
            )
        self.assertEqual(res_tasks.exit_code, 2)
        self.assertIn("Input file not found", res_tasks.stderr)
        with self.assertRaises(FileNotFoundError):
            cli_module.run_pipeline(config=self.config_path, tasks=missing_tasks)

        # 3. Non-list tasks JSON -> exit 2 on CLI; ValueError from run_pipeline.
        bad_tasks = self.tmp / "bad_tasks.json"
        bad_tasks.write_text('{"not": "a list"}', encoding="utf-8")
        with patch("video_captioning.cli.configure_cli_logging"):
            res_bad_tasks = self.runner.invoke(
                cli_module.app,
                ["run", "--config", str(self.config_path), "--tasks", str(bad_tasks)],
            )
        self.assertEqual(res_bad_tasks.exit_code, 2)
        self.assertIn("Input JSON must be a list", res_bad_tasks.stderr)
        with self.assertRaises(ValueError):
            cli_module.run_pipeline(config=self.config_path, tasks=bad_tasks)

        # 4. Output write failure (target is an existing directory) -> exit 1 on CLI; OSError from run_pipeline.
        dir_output = self.tmp / "output_is_a_dir"
        dir_output.mkdir()
        cm = self._mock_pipeline([])
        with (
            patch("video_captioning.cli.configure_cli_logging"),
            patch("video_captioning.cli.main.Pipeline.from_config", return_value=cm),
        ):
            res_out = self.runner.invoke(
                cli_module.app,
                [
                    "run",
                    "--config", str(self.config_path),
                    "--tasks", str(self.tasks_path),
                    "--output", str(dir_output),
                ],
            )
            self.assertEqual(res_out.exit_code, 1)
            self.assertIn("error:", res_out.stderr)
            with self.assertRaises(OSError):
                cli_module.run_pipeline(
                    config=self.config_path,
                    tasks=self.tasks_path,
                    output=dir_output,
                )

        # 5. Unexpected ValueError during pipeline execution is not reported as input/config error (code 2).
        failing_cm = self._mock_pipeline([])
        failing_cm.__aenter__.return_value.run = AsyncMock(side_effect=ValueError("internal bug"))
        with (
            patch("video_captioning.cli.configure_cli_logging"),
            patch("video_captioning.cli.main.Pipeline.from_config", return_value=failing_cm),
        ):
            res_internal = self.runner.invoke(
                cli_module.app,
                ["run", "--config", str(self.config_path), "--tasks", str(self.tasks_path)],
            )
        self.assertEqual(res_internal.exit_code, 1)
        self.assertIsInstance(res_internal.exception, ValueError)

    def test_patched_run_pipeline_maps_oserror_to_1_and_config_error_to_2(self) -> None:
        with (
            patch("video_captioning.cli.configure_cli_logging"),
            patch("video_captioning.cli.run_pipeline", side_effect=OSError("disk full")),
        ):
            res_io = self.runner.invoke(cli_module.app, ["run"])
        self.assertEqual(res_io.exit_code, 1)
        self.assertIn("disk full", res_io.stderr)

        with (
            patch("video_captioning.cli.configure_cli_logging"),
            patch("video_captioning.cli.run_pipeline", side_effect=ConfigError("bad config")),
        ):
            res_cfg = self.runner.invoke(cli_module.app, ["run"])
        self.assertEqual(res_cfg.exit_code, 2)
        self.assertIn("bad config", res_cfg.stderr)

    def test_project_root_resolves_repo_even_from_external_cwd(self) -> None:
        with chdir(self.tmp):
            self.assertEqual(cli_module._project_root(), REPO_ROOT)


if __name__ == "__main__":
    unittest.main()

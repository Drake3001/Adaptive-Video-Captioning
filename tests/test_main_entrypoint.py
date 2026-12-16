"""Regression tests for the ``main`` entry point (config -> input -> pipeline -> output).

The model client factory, video download and preprocessing worker are
replaced by test doubles so these tests run offline.
"""

import json
import os
from urllib.error import HTTPError
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import openai
from typer.testing import CliRunner

from video_captioning import cli as main
from video_captioning import config as workflow_config
from video_captioning.config import ConfigError, load_pipeline_config
from video_captioning.inference import load_prompt
from video_captioning.inference import ModelRequestError
from video_captioning.preprocessing import PreprocessingConfig, UploadMode
from video_captioning.preprocessing.types import GridImage, PreprocessedVideo, VideoMetadata

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

CHRONOLOGICAL_JSON = json.dumps({
    "global_scene_setting": "A kitchen",
    "global_camera": "Static shot",
    "events": [{"order": 1, "key_actions": ["chef chops onions"], "camera_changes": "none"}],
    "grid_artifacts_ignored": True,
})


def _captions(result: dict[str, Any]) -> dict[str, str | None]:
    return {caption["style"]: caption.get("text") for caption in result["captions"]}


class FakeModelClient:
    """Stands in for AsyncChatClient (``chat`` + ``aclose``); never touches the network."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.vlm_response = CHRONOLOGICAL_JSON
        self.grid_calls: list[list[dict[str, Any]]] = []
        self.frame_calls: list[list[dict[str, Any]]] = []
        self.caption_prompts: list[str] = []
        self.closed = False

    async def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
        system, user = messages[0]["content"], messages[1]["content"]
        if isinstance(user, str):
            return await self._caption(system, user)
        if "video frame at" in user[0]["text"]:
            self.frame_calls.append(messages)
            return f"```json\n{self.vlm_response}\n```"
        self.grid_calls.append(messages)
        return self.vlm_response

    async def aclose(self) -> None:
        self.closed = True

    async def _caption(self, system: str, user: str, **_kwargs: Any) -> str:
        self.caption_prompts.append(user)
        if self.kwargs.get("model") == "broken-model":
            # Raw SDK/transport text must never reach results or logs.
            request = httpx.Request("POST", "https://api.example.test/v1?key=sk-live-SECRET123")
            failure = ModelRequestError.from_sdk_error(openai.APIConnectionError(request=request))
            failure.args = ("Model API request failed: payload sk-live-SECRET123",)
            raise failure
        return f"caption via {self.kwargs.get('model')}"


def _preprocessed(task_id: str, upload_mode: UploadMode) -> PreprocessedVideo:
    frames = upload_mode == "frames"
    return PreprocessedVideo(
        upload_mode=upload_mode,
        metadata=VideoMetadata(path=f"videos/{task_id}.mp4", duration_sec=2.0, fps=1.0, frame_count=2, width=64, height=64),
        sampled_count=2,
        post_pruned_count=2,
        frame_timestamps=[0.0, 1.0],
        frames_b64=["ZnJhbWUx", "ZnJhbWUy"] if frames else [],
        grids=[] if frames else [GridImage("Z3JpZA==", 2, 2, 0, 2, 1, 128, 64)],
    )


class MainEntrypointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.clients: list[FakeModelClient] = []
        self.preprocess_configs: list[PreprocessingConfig] = []
        self.downloads: list[tuple[str, bool]] = []
        self.fail_task_ids: set[str] = set()

        # Container paths point at non-existent locations unless a test opts in.
        missing = self.tmp / "absent"
        for target, value in (
            ("video_captioning.cli.CONTAINER_INPUT_PATH", missing / "input" / "tasks.json"),
            ("video_captioning.cli.CONTAINER_OUTPUT_PATH", missing / "output" / "results.json"),
            ("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", missing / "config" / "pipeline.yaml"),
            ("video_captioning.cli.configure_cli_logging", MagicMock()),
            ("video_captioning.pipeline.pipeline.create_async_chat_client", self._make_client),
            ("video_captioning.storage.videos.VideoStore.fetch", self._fake_fetch()),
            ("video_captioning.pipeline.execution.StageWorkers.preprocess", self._fake_preprocess),
            ("video_captioning.pipeline.execution.ProcessPoolExecutor", MagicMock()),
        ):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- fakes ---------------------------------------------------------------

    def _make_client(self, **kwargs: Any) -> FakeModelClient:
        client = FakeModelClient(**kwargs)
        self.clients.append(client)
        return client

    def _fake_fetch(self):
        """Replaces ``VideoStore.fetch`` (runs in the download thread, never opens a URL)."""

        def fetch(store, task, cancel=None) -> Path:
            self.downloads.append((task.task_id, not store.download))
            if task.task_id in self.fail_task_ids:
                raise HTTPError(f"{task.video_url}?X-Goog-Signature=SECRET", 403, "Forbidden SECRET", None, None)
            return store.directory / f"{task.task_id}.mp4"

        return fetch

    async def _fake_preprocess(self, task_id, video_path, config) -> PreprocessedVideo:
        self.preprocess_configs.append(config)
        return _preprocessed(task_id, config.encoding.upload_mode)

    # -- helpers -------------------------------------------------------------

    def _write_tasks(self, path: Path, tasks: list[dict[str, Any]]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tasks), encoding="utf-8")
        return path

    def _write_config(
        self,
        upload_mode: str,
        *,
        name: str = "pipeline.yaml",
        sarcastic_model: str = "fake-sarcastic",
        tasks: list[dict[str, Any]] | None = None,
    ) -> Path:
        tasks_path = self._write_tasks(
            self.tmp / "in" / "tasks.json",
            tasks
            or [
                {"task_id": "v1", "video_url": "https://example.test/a.mp4", "styles": ["formal", "sarcastic"]},
                {"task_id": "v2", "video_url": "https://example.test/b.mp4"},
            ],
        )
        self.tasks_path = tasks_path
        config_path = self.tmp / name
        config_path.write_text(
            f"""
preprocessing:
  sampling:
    method: adaptive
    max_frames: 8
  encoding:
    upload_mode: {upload_mode}
inference:
  analysis:
    provider: openrouter
    model: fake-vlm
    prompt: detailed_chronological
  captions:
    provider: openrouter
    model: fake-caption
    styles:
      formal: {{}}
      sarcastic:
        model: {sarcastic_model}
        temperature: 0.4
      humorous_tech: {{}}
      humorous_non_tech: {{}}
""",
            encoding="utf-8",
        )
        return config_path

    def _run(self, config_path: Path, **kwargs: Any) -> None:
        """Run the ``video-caption run`` CLI with run-time paths inside the temporary directory."""
        tasks = kwargs.pop("tasks", str(self.tasks_path))
        output = kwargs.pop("output", str(self.tmp / "out" / "results.json"))
        videos_dir = kwargs.pop("videos_dir", str(self.tmp / "videos"))
        skip_download = kwargs.pop("skip_download", False)
        self.assertEqual(kwargs, {})

        args = [
            "run",
            "--config", str(config_path),
            "--tasks", str(tasks),
            "--output", str(output),
            "--videos-dir", str(videos_dir),
        ]
        if skip_download:
            args.append("--skip-download")

        result = CliRunner().invoke(main.app, args)
        self.assertEqual(result.exit_code, 0, result.stderr or result.stdout)

    def _read_results(self, path: Path) -> list[dict[str, Any]]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _vlm_client(self) -> FakeModelClient:
        return next(c for c in self.clients if c.kwargs.get("model") == "fake-vlm")

    # -- tests ---------------------------------------------------------------

    def test_grid_mode_writes_results_to_configured_local_path(self) -> None:
        self._run(self._write_config("grid"))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual([r["task_id"] for r in results], ["v1", "v2"])
        self.assertEqual(results[0], {
            "task_id": "v1",
            "status": "success",
            "captions": [
                {"style": "formal", "text": "caption via fake-caption"},
                {"style": "sarcastic", "text": "caption via fake-sarcastic"},
            ],
        })
        # Task without explicit styles falls back to the configured style list.
        self.assertEqual(list(_captions(results[1])), STYLES)
        self.assertEqual(results[1]["status"], "success")
        # The validated analysis (not the raw text) is what reaches the caption prompt.
        caption_client = next(c for c in self.clients if c.kwargs.get("model") == "fake-caption")
        self.assertIn('"global_scene_setting": "A kitchen"', caption_client.caption_prompts[0])

        vlm = self._vlm_client()
        self.assertEqual((len(vlm.grid_calls), vlm.frame_calls), (2, []))
        system, user = vlm.grid_calls[-1][0]["content"], vlm.grid_calls[-1][1]["content"][0]["text"]
        grid_prompt = load_prompt("detailed_chronological")
        self.assertEqual(system, grid_prompt.system)
        self.assertTrue(user.endswith(grid_prompt.user))
        self.assertIn("1x2 grid", user)
        # Every client the application created is closed when the run ends.
        self.assertTrue(self.clients and all(c.closed for c in self.clients))
        self.assertTrue(all(c.encoding.upload_mode == "grid" for c in self.preprocess_configs))
        self.assertEqual(self.downloads, [("v1", False), ("v2", False)])

    def test_frames_mode_uses_individual_frames_and_frames_prompt(self) -> None:
        self._run(self._write_config("frames"))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual([r["task_id"] for r in results], ["v1", "v2"])
        self.assertEqual([r["status"] for r in results], ["success", "success"])
        vlm = self._vlm_client()
        self.assertEqual((len(vlm.frame_calls), vlm.grid_calls), (2, []))
        frames_prompt = load_prompt("detailed_chronological_frames")
        system, user = vlm.frame_calls[-1][0]["content"], vlm.frame_calls[-1][1]["content"][0]["text"]
        self.assertEqual(system, frames_prompt.system)
        self.assertTrue(user.endswith(frames_prompt.user))
        self.assertIn("Image 2: video frame at 1.0 seconds.", user)
        self.assertTrue(all(c.encoding.upload_mode == "frames" for c in self.preprocess_configs))

    def test_failed_task_is_isolated_and_output_is_still_written(self) -> None:
        self.fail_task_ids = {"v1"}
        self._run(self._write_config("grid"))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertNotIn("SECRET", (self.tmp / "out" / "results.json").read_text(encoding="utf-8"))
        error = "DownloadError: HTTP 403"
        self.assertEqual(results[0], {
            "task_id": "v1",
            "status": "failed",
            "captions": [
                {"style": "formal", "error": error},
                {"style": "sarcastic", "error": error},
            ],
            "error": error,
        })
        self.assertEqual(results[1]["task_id"], "v2")
        self.assertEqual(results[1]["status"], "success")
        self.assertTrue(all(_captions(results[1]).values()))

    def test_single_style_failure_keeps_other_captions(self) -> None:
        self._run(self._write_config("grid", sarcastic_model="broken-model"))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual(results[0], {
            "task_id": "v1",
            "status": "partial",
            "captions": [
                {"style": "formal", "text": "caption via fake-caption"},
                {"style": "sarcastic", "error": "ModelRequestError: connection error"},
            ],
        })
        self.assertEqual(results[1]["status"], "partial")
        self.assertNotIn("SECRET", (self.tmp / "out" / "results.json").read_text(encoding="utf-8"))

    def test_clients_only_for_requested_known_styles_and_mixed_styles_are_partial(self) -> None:
        tasks = [{
            "task_id": "v1",
            "video_url": "https://example.test/a.mp4",
            "styles": ["formal", "not_a_style"],
        }]
        self._run(self._write_config("grid", tasks=tasks))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual(results[0]["status"], "partial")
        self.assertEqual(_captions(results[0]), {"formal": "caption via fake-caption", "not_a_style": None})
        # The sarcastic override (its own model) is not requested, so no client for it.
        self.assertEqual(sorted(c.kwargs["model"] for c in self.clients), ["fake-caption", "fake-vlm"])

    def test_only_unknown_styles_create_no_clients_and_need_no_keys(self) -> None:
        tasks = [{"task_id": "v1", "video_url": "https://example.test/a.mp4", "styles": ["nope"]}]
        self._run(self._write_config("grid", tasks=tasks))

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual(results[0]["status"], "failed")
        self.assertIn("No caption client configured for styles: nope", results[0]["error"])
        self.assertEqual((self.clients, self.downloads), ([], []))

    def test_all_styles_failed_gives_task_error_and_keeps_style_details(self) -> None:
        config_path = self._write_config(
            "grid",
            sarcastic_model="broken-model",
            tasks=[{"task_id": "v1", "video_url": "https://example.test/a.mp4", "styles": ["sarcastic"]}],
        )
        self._run(config_path)

        self.assertEqual(self._read_results(self.tmp / "out" / "results.json"), [{
            "task_id": "v1",
            "status": "failed",
            "captions": [{"style": "sarcastic", "error": "ModelRequestError: connection error"}],
            "error": "All caption styles failed",
        }])

    def test_empty_caption_text_is_a_style_error(self) -> None:
        config_path = self._write_config("grid")
        original = FakeModelClient._caption

        async def blank_formal(client: FakeModelClient, system: str, user: str, **kwargs: Any) -> str:
            text = await original(client, system, user, **kwargs)
            return "   " if client.kwargs.get("model") == "fake-caption" else text

        with patch.object(FakeModelClient, "_caption", blank_formal):
            self._run(config_path)

        first = self._read_results(self.tmp / "out" / "results.json")[0]
        self.assertEqual(first["status"], "partial")
        self.assertEqual(first["captions"][0], {"style": "formal", "error": "EmptyCaption: model returned no text"})

    def test_analysis_not_matching_prompt_schema_fails_task_before_captions(self) -> None:
        config_path = self._write_config("grid")
        with patch.object(FakeModelClient, "__init__", _init_with_vlm_response('{"summary": "wrong shape"}')):
            self._run(config_path)

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual([r["status"] for r in results], ["failed", "failed"])
        self.assertIn("ChronologicalAnalysis", results[0]["error"])
        self.assertTrue(all(c.caption_prompts == [] for c in self.clients))

    def test_invalid_records_fail_in_place_without_downloads(self) -> None:
        config_path = self._write_config(
            "grid",
            tasks=[
                {"task_id": "../escape", "video_url": "https://example.test/a.mp4"},
                {"task_id": "ok1", "video_url": "https://example.test/b.mp4", "styles": ["formal"]},
                {"task_id": "bad-url", "video_url": "ftp://example.test/c.mp4?token=SECRET"},
                {"task_id": "nostyle", "video_url": "https://example.test/d.mp4", "styles": ["no_such_style"]},
                "not an object",
                {"task_id": " OK1 ", "video_url": "https://example.test/other.mp4", "styles": ["formal"]},
            ],
        )
        self._run(config_path)

        results = self._read_results(self.tmp / "out" / "results.json")
        self.assertEqual(
            [(r["task_id"], r["status"]) for r in results],
            [("#0", "failed"), ("ok1", "success"), ("bad-url", "failed"),
             ("nostyle", "failed"), ("#4", "failed"), ("#5", "failed")],
        )
        self.assertIn("duplicate of the task at index 1", results[5]["error"])
        self.assertNotIn("SECRET", (self.tmp / "out" / "results.json").read_text(encoding="utf-8"))
        self.assertIn("task_id", results[0]["error"])
        self.assertIn("video_url", results[2]["error"])
        self.assertEqual(results[3]["captions"][0]["style"], "no_such_style")
        # Only the valid task with a known style reached the download stage.
        self.assertEqual(self.downloads, [("ok1", False)])

    def test_container_paths_override_config_input_and_output(self) -> None:
        container = self.tmp / "container"
        container_input = self._write_tasks(
            container / "input" / "tasks.json",
            [{"task_id": "c1", "video_url": "https://example.test/c.mp4", "styles": ["formal"]}],
        )
        container_output = container / "output" / "results.json"
        container_output.parent.mkdir(parents=True)
        mounted_config = container / "config" / "pipeline.yaml"
        mounted_config.parent.mkdir(parents=True)
        mounted_config.write_text(self._write_config("frames").read_text(encoding="utf-8"), encoding="utf-8")

        with (
            patch("video_captioning.cli.CONTAINER_INPUT_PATH", container_input),
            patch("video_captioning.cli.CONTAINER_OUTPUT_PATH", container_output),
            patch("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", mounted_config),
        ):
            result = CliRunner().invoke(main.app, ["run"])  # default --config: mounted /config/pipeline.yaml must win
            self.assertEqual(result.exit_code, 0, result.stderr or result.stdout)

        self.assertEqual(self._read_results(container_output), [
            {
                "task_id": "c1",
                "status": "success",
                "captions": [{"style": "formal", "text": "caption via fake-caption"}],
            },
        ])
        self.assertFalse((self.tmp / "out" / "results.json").exists())
        self.assertEqual(len(self._vlm_client().frame_calls), 1)

    def test_explicit_missing_config_does_not_fall_back(self) -> None:
        missing_cfg = str(self.tmp / "does-not-exist.yaml")
        with self.assertRaises(ConfigError):
            main.run_pipeline(config=missing_cfg)
        result = CliRunner().invoke(main.app, ["run", "--config", missing_cfg])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("Pipeline config not found", result.stderr)

    def test_explicit_default_filename_does_not_use_mounted_config(self) -> None:
        local_dir = self.tmp / "config"
        local_dir.mkdir()
        self._write_config("grid").rename(local_dir / "pipeline.yaml")
        mounted_config = self._write_config("frames", name="mounted.yaml")
        with (
            chdir(self.tmp),
            patch("video_captioning.cli._project_root", return_value=self.tmp),
            patch("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", mounted_config),
        ):
            result = CliRunner().invoke(
                main.app,
                [
                    "run",
                    "--config", "config/pipeline.yaml",
                    "--tasks", str(self.tasks_path),
                    "--output", str(self.tmp / "out" / "results.json"),
                ],
            )
            self.assertEqual(result.exit_code, 0, result.stderr or result.stdout)
        self.assertEqual(len(self._vlm_client().grid_calls), 2)

    def test_skip_download_flag_disables_network_downloads(self) -> None:
        self._run(self._write_config("grid"), skip_download=True)
        self.assertEqual(self.downloads, [("v1", True), ("v2", True)])


def _init_with_vlm_response(response: str):
    original_init = FakeModelClient.__init__

    def init(self: FakeModelClient, **kwargs: Any) -> None:
        original_init(self, **kwargs)
        self.vlm_response = response

    return init


class ConfigPathResolutionTests(unittest.TestCase):
    def test_default_path_uses_project_config_without_container_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "config").mkdir()
            (root / "config" / "pipeline.yaml").write_text("{}\n", encoding="utf-8")
            other_cwd = root / "elsewhere"
            other_cwd.mkdir()
            previous_cwd = os.getcwd()
            os.chdir(other_cwd)
            try:
                with patch("video_captioning.config.pipeline.CONTAINER_CONFIG_PATH", root / "absent.yaml"):
                    resolved = workflow_config.resolve_config_path(
                        None, root
                    )
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(resolved, (root / "config" / "pipeline.yaml").resolve())

    def test_example_config_is_valid(self) -> None:
        cfg = load_pipeline_config(PROJECT_ROOT / "config" / "pipeline.example.yaml", project_root=PROJECT_ROOT)
        self.assertEqual(cfg.preprocessing.encoding.upload_mode, "grid")
        self.assertEqual(cfg.inference.captions.configured_styles(), STYLES)

    def test_repository_configs_are_valid(self) -> None:
        cfg = load_pipeline_config(PROJECT_ROOT / "config" / "pipeline.yaml", project_root=PROJECT_ROOT)
        self.assertEqual(cfg.preprocessing.encoding.upload_mode, "frames")
        self.assertEqual(cfg.inference.captions.model_for_style("sarcastic").provider, "openrouter")

    def test_cli_defaults_use_container_paths_only_when_present(self) -> None:
        root = Path("/project")
        with tempfile.TemporaryDirectory() as tmpdir:
            absent = Path(tmpdir) / "absent"
            with (
                patch("video_captioning.cli.CONTAINER_INPUT_PATH", absent / "tasks.json"),
                patch("video_captioning.cli.CONTAINER_OUTPUT_PATH", absent / "results.json"),
            ):
                self.assertEqual(main._default_tasks_path(root), root / "input" / "tasks.json")
                self.assertEqual(main._default_output_path(root), root / "output" / "results.json")


if __name__ == "__main__":
    unittest.main()

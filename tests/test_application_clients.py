"""Model clients (and so API keys) are created only for providers the tasks need."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from video_captioning.config import PipelineConfig
from video_captioning.inference import ModelConfigError
from video_captioning.inference import ModelSettings
from video_captioning.pipeline import Pipeline, TaskOutcome
from video_captioning.pipeline import pipeline as application
from video_captioning.schemas import VideoResult, VideoTask


async def caption_videos(cfg, tasks, *, client_factory=None):
    async with Pipeline.from_config(cfg, videos_dir=Path("videos"), client_factory=client_factory) as pipeline:
        return await pipeline.run(tasks)

FORMAL_ON_FIREWORKS = {
    "inference": {
        "analysis": {"provider": "fireworks", "model": "accounts/fireworks/models/vlm"},
        "captions": {
            "provider": "openrouter",
            "model": "openrouter/caption",
            "styles": {"formal": {"provider": "fireworks", "model": "accounts/fireworks/models/llm"}},
        },
    }
}


def _settings_with(**keys: str) -> ModelSettings:
    with patch.dict(os.environ, {}, clear=True):
        return ModelSettings(_env_file=None, **keys)


class CaptionClientScopeTests(unittest.TestCase):
    def _caption(self, cfg: PipelineConfig, settings: ModelSettings) -> AsyncMock:
        run = AsyncMock(return_value=[TaskOutcome(result=VideoResult.failure("v1", "stubbed"))])
        with (
            patch("video_captioning.inference.config.ModelSettings.load", return_value=settings),
            patch.object(application, "run_video_tasks", run),
        ):
            asyncio.run(
                caption_videos(cfg, [VideoTask(task_id="v1", video_url="https://example.test/a.mp4")])
            )
        return run

    def test_formal_override_on_fireworks_needs_no_openrouter_key(self) -> None:
        cfg = PipelineConfig.model_validate(FORMAL_ON_FIREWORKS)

        run = self._caption(cfg, _settings_with(fireworks_api_key="fw-test-key"))

        captioner = run.await_args.kwargs["captioner"]
        self.assertEqual(captioner.styles, ["formal"])
        self.assertEqual(captioner._styles["formal"].model.config.provider, "fireworks")
        self.assertEqual(run.await_args.kwargs["analyzer"].model.config.provider, "fireworks")

    def test_requested_style_on_a_provider_without_key_fails_without_processing(self) -> None:
        data = {**FORMAL_ON_FIREWORKS}
        data["inference"] = {**data["inference"], "captions": {
            **data["inference"]["captions"], "styles": ["formal"],
        }}
        cfg = PipelineConfig.model_validate(data)
        run = AsyncMock()
        with (
            patch("video_captioning.inference.config.ModelSettings.load",
                  return_value=_settings_with(fireworks_api_key="fw-test-key")),
            patch.object(application, "run_video_tasks", run),
        ):
            results = asyncio.run(caption_videos(
                cfg, [VideoTask(task_id="v1", video_url="https://example.test/a.mp4")]
            ))

        run.assert_not_awaited()  # no download, preprocessing or analysis
        self.assertEqual(results[0].status, "failed")
        self.assertIn("ModelConfigError: Missing API key", results[0].captions[0].error)
        self.assertIn("OPENROUTER_API_KEY", results[0].captions[0].error)

    def test_style_without_key_does_not_block_other_styles_or_tasks(self) -> None:
        data = {**FORMAL_ON_FIREWORKS}
        data["inference"] = {**data["inference"], "captions": {
            **data["inference"]["captions"],
            "styles": {"formal": {"provider": "fireworks", "model": "fw-llm"}, "sarcastic": {}},
        }}
        cfg = PipelineConfig.model_validate(data)

        run = self._caption(cfg, _settings_with(fireworks_api_key="fw-test-key"))

        kwargs = run.await_args.kwargs
        self.assertEqual(kwargs["captioner"].styles, ["formal"])
        self.assertEqual(list(kwargs["unavailable_styles"]), ["sarcastic"])
        self.assertTrue(kwargs["unavailable_styles"]["sarcastic"].startswith("ModelConfigError:"))

    def test_analysis_model_config_error_still_stops_the_run(self) -> None:
        data = {**FORMAL_ON_FIREWORKS}
        data["inference"] = {**data["inference"], "captions": {
            **data["inference"]["captions"], "styles": ["formal"],
        }}
        cfg = PipelineConfig.model_validate(data)  # formal on openrouter, analysis on fireworks
        with self.assertRaises(ModelConfigError):
            self._caption(cfg, _settings_with(openrouter_api_key="or-test-key"))


class ClientLifecycleTests(unittest.TestCase):
    def test_created_clients_are_closed_even_when_the_run_fails(self) -> None:
        created: list[AsyncMock] = []

        def factory(**kwargs):
            client = AsyncMock()
            client.kwargs = kwargs
            created.append(client)
            return client

        cfg = PipelineConfig.model_validate({
            "inference": {
                "analysis": {"model": "vlm"},
                "captions": {"model": "llm", "styles": {"formal": {}, "sarcastic": {"model": "llm-2"}}},
            }
        })
        run = AsyncMock(side_effect=RuntimeError("boom"))
        with patch.object(application, "run_video_tasks", run), self.assertRaises(RuntimeError):
            asyncio.run(caption_videos(
                cfg,
                [VideoTask(task_id="v1", video_url="https://example.test/a.mp4")],
                client_factory=factory,
            ))

        # vlm, llm and llm-2: one client per distinct model config, all closed.
        self.assertEqual(sorted(c.kwargs["model"] for c in created), ["llm", "llm-2", "vlm"])
        for client in created:
            client.aclose.assert_awaited_once_with()


if __name__ == "__main__":
    unittest.main()

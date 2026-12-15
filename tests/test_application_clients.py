"""Model clients (and so API keys) are created only for providers the tasks need."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from video_captioning.config import PipelineConfig
from video_captioning.inference import ModelConfigError
from video_captioning.inference import ModelSettings
from video_captioning.schemas import VideoResult, VideoTask
from video_captioning.workflow import application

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
        run = AsyncMock(return_value=[VideoResult.failure("v1", "stubbed")])
        with (
            patch("video_captioning.inference.config.ModelSettings.load", return_value=settings),
            patch.object(application, "run_workflow_tasks", run),
        ):
            asyncio.run(
                application.caption_videos(
                    cfg,
                    [VideoTask(task_id="v1", video_url="https://example.test/a.mp4")],
                    videos_dir=Path("videos"),
                )
            )
        return run

    def test_formal_override_on_fireworks_needs_no_openrouter_key(self) -> None:
        cfg = PipelineConfig.model_validate(FORMAL_ON_FIREWORKS)

        run = self._caption(cfg, _settings_with(fireworks_api_key="fw-test-key"))

        captioner = run.await_args.kwargs["captioner"]
        self.assertEqual(captioner.styles, ["formal"])
        self.assertEqual(captioner._styles["formal"].model.config.provider, "fireworks")
        self.assertEqual(run.await_args.kwargs["analyzer"].model.config.provider, "fireworks")

    def test_requested_style_on_a_provider_without_key_still_fails(self) -> None:
        data = {**FORMAL_ON_FIREWORKS}
        data["inference"] = {**data["inference"], "captions": {
            **data["inference"]["captions"], "styles": ["formal"],
        }}
        cfg = PipelineConfig.model_validate(data)

        with self.assertRaises(ModelConfigError):
            self._caption(cfg, _settings_with(fireworks_api_key="fw-test-key"))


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
        with patch.object(application, "run_workflow_tasks", run), self.assertRaises(RuntimeError):
            asyncio.run(application.caption_videos(
                cfg,
                [VideoTask(task_id="v1", video_url="https://example.test/a.mp4")],
                videos_dir=Path("videos"),
                client_factory=factory,
            ))

        # vlm, llm and llm-2: one client per distinct model config, all closed.
        self.assertEqual(sorted(c.kwargs["model"] for c in created), ["llm", "llm-2", "vlm"])
        for client in created:
            client.aclose.assert_awaited_once_with()


if __name__ == "__main__":
    unittest.main()

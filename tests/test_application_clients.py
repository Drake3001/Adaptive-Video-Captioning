"""Model clients (and so API keys) are created only for providers the tasks need."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from video_captioning.config import PipelineConfig
from video_captioning.models.config import ModelConfigError
from video_captioning.models.settings import ModelSettings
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
            patch("video_captioning.models.config.ModelSettings.load", return_value=settings),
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

        clients = run.await_args.kwargs["caption_clients"]
        self.assertEqual(list(clients), ["formal"])
        self.assertEqual(clients["formal"].config.provider, "fireworks")
        self.assertEqual(run.await_args.kwargs["vlm_client"].config.provider, "fireworks")

    def test_requested_style_on_a_provider_without_key_still_fails(self) -> None:
        data = {**FORMAL_ON_FIREWORKS}
        data["inference"] = {**data["inference"], "captions": {
            **data["inference"]["captions"], "styles": ["formal"],
        }}
        cfg = PipelineConfig.model_validate(data)

        with self.assertRaises(ModelConfigError):
            self._caption(cfg, _settings_with(fireworks_api_key="fw-test-key"))


if __name__ == "__main__":
    unittest.main()

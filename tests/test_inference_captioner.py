"""Captioner and VideoAnalyzer with fake chat models (no SDK, no network)."""

import unittest
from dataclasses import dataclass, field
from unittest.mock import AsyncMock

from video_captioning.inference import (
    Captioner,
    StyleModel,
    VideoAnalyzer,
    analysis_prompt_name,
    build_caption_prompt,
    caption_temperature_for_style,
    list_caption_styles,
)
from video_captioning.inference.errors import ModelResponseError
from video_captioning.schemas import AnalysisValidationError, ChronologicalAnalysis, GenericAnalysis

CHRONOLOGICAL = (
    '{"global_scene_setting": "A kitchen", "global_camera": "Static",'
    ' "events": [{"order": 1, "key_actions": ["chop"], "camera_changes": "none"}]}'
)
GRID_META = {"frame_count": 2, "cols": 2, "rows": 1, "empty_cells": 0, "width_px": 64, "height_px": 32}


def _fake(reply: str) -> AsyncMock:
    model = AsyncMock()
    model.chat = AsyncMock(return_value=reply)
    return model


@dataclass
class FakeVideo:
    upload_mode: str = "grid"
    grids_b64: list[str] = field(default_factory=lambda: ["g1"])
    grids_meta: list[dict[str, int]] = field(default_factory=lambda: [GRID_META])
    frames_b64: list[str] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)


class CaptionPromptTests(unittest.TestCase):
    def test_list_caption_styles_includes_expected_styles(self) -> None:
        self.assertEqual(
            list_caption_styles(), ["formal", "humorous_non_tech", "humorous_tech", "sarcastic"]
        )

    def test_build_caption_prompt_inserts_pretty_json(self) -> None:
        prompt = build_caption_prompt(
            "formal", {"events": [{"order": 1, "description": "A person paddles."}]}
        )
        self.assertIn('"events": [', prompt)
        self.assertIn('"description": "A person paddles."', prompt)
        self.assertNotIn("[INSERT_VIDEO_JSON_HERE]", prompt)

    def test_build_caption_prompt_accepts_analysis_models(self) -> None:
        analysis = GenericAnalysis.model_validate({"setting": "ocean"})
        self.assertIn('"setting": "ocean"', build_caption_prompt("formal", analysis))

    def test_humorous_styles_use_higher_temperature(self) -> None:
        self.assertEqual(caption_temperature_for_style("formal"), 0.7)
        for style in ("humorous_non_tech", "humorous_tech", "sarcastic"):
            self.assertEqual(caption_temperature_for_style(style), 1.0)


class CaptionerTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_style_default_temperature_and_text_messages(self) -> None:
        model = _fake("caption")
        captioner = Captioner({"humorous_tech": StyleModel(model, max_tokens=50)})

        text = await captioner.caption({"setting": "ocean"}, "humorous_tech")

        self.assertEqual(text, "caption")
        messages = model.chat.await_args.args[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn('"setting": "ocean"', messages[1]["content"])
        self.assertEqual(
            model.chat.await_args.kwargs,
            {"temperature": 1.0, "max_tokens": 50, "timeout_seconds": None},
        )

    async def test_explicit_temperature_wins(self) -> None:
        model = _fake("caption")
        await Captioner({"formal": StyleModel(model, temperature=0.3)}).caption({}, "formal")
        self.assertEqual(model.chat.await_args.kwargs["temperature"], 0.3)

    async def test_supports_only_configured_styles(self) -> None:
        captioner = Captioner({"formal": StyleModel(_fake("x"))})
        self.assertEqual(captioner.styles, ["formal"])
        self.assertTrue(captioner.supports("formal"))
        self.assertFalse(captioner.supports("sarcastic"))
        with self.assertRaises(KeyError):
            await captioner.caption({}, "sarcastic")


class VideoAnalyzerTests(unittest.IsolatedAsyncioTestCase):
    async def test_grid_mode_sends_grids_with_layout_and_validates(self) -> None:
        model = _fake(f"```json\n{CHRONOLOGICAL}\n```")

        analysis = await VideoAnalyzer(model).analyze(FakeVideo())

        self.assertIsInstance(analysis, ChronologicalAnalysis)
        self.assertEqual(analysis.global_scene_setting, "A kitchen")
        user = model.chat.await_args.args[0][1]["content"]
        self.assertIn("1x2 grid", user[0]["text"])
        self.assertEqual(user[1]["image_url"]["url"], "data:image/jpeg;base64,g1")

    async def test_frames_mode_switches_prompt_and_sends_timestamps(self) -> None:
        model = _fake(CHRONOLOGICAL)
        video = FakeVideo(upload_mode="frames", frames_b64=["f1", "f2"], frame_timestamps=[0.0, 2.5])

        await VideoAnalyzer(model, "detailed_chronological").analyze(video)

        user = model.chat.await_args.args[0][1]["content"]
        self.assertIn("video frame at 2.5 seconds", user[0]["text"])
        self.assertEqual(len(user), 3)
        self.assertEqual(
            analysis_prompt_name("detailed_chronological", "frames"), "detailed_chronological_frames"
        )
        self.assertEqual(analysis_prompt_name("concise_factual", "frames"), "concise_factual")

    async def test_schema_mismatch_and_non_json_are_errors(self) -> None:
        with self.assertRaises(AnalysisValidationError):
            await VideoAnalyzer(_fake('{"events": "nope"}')).analyze(FakeVideo())
        with self.assertRaises(ModelResponseError):
            await VideoAnalyzer(_fake("no json here")).analyze(FakeVideo())

    def test_unknown_prompt_is_rejected_up_front(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Available"):
            VideoAnalyzer(_fake("{}"), "does_not_exist")


if __name__ == "__main__":
    unittest.main()

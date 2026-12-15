import unittest

from video_captioning.inference import (
    list_caption_styles,
    list_prompt_names,
    load_caption_template,
    load_prompt,
    load_prompts,
)


class PromptLoaderTests(unittest.TestCase):
    def test_list_prompt_names_includes_video_analysis_approaches(self) -> None:
        names = list_prompt_names()
        self.assertIn("detailed_chronological", names)
        self.assertIn("structured_breakdown", names)
        self.assertIn("concise_factual", names)

    def test_load_prompt_returns_system_and_user(self) -> None:
        prompt = load_prompt("concise_factual")
        self.assertEqual(prompt.name, "concise_factual")
        self.assertIn("video analyst", prompt.system.lower())
        self.assertIn("json", prompt.system.lower())
        self.assertIn("factual", prompt.user.lower())
        self.assertIn("setting", prompt.user.lower())

    def test_load_prompts_defaults_to_all(self) -> None:
        prompts = load_prompts()
        self.assertEqual(len(prompts), len(list_prompt_names()))

    def test_load_prompts_can_select_one(self) -> None:
        prompts = load_prompts(["structured_breakdown"])
        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0].name, "structured_breakdown")

    def test_all_eight_packaged_prompts_load(self) -> None:
        self.assertEqual(
            list_prompt_names(),
            ["concise_factual", "detailed_chronological", "detailed_chronological_frames", "structured_breakdown"],
        )
        for prompt in load_prompts():
            self.assertTrue(prompt.system and prompt.user)
        for style in list_caption_styles():
            self.assertIn("[INSERT_VIDEO_JSON_HERE]", load_caption_template(style))
        self.assertEqual(len(list_prompt_names()) + len(list_caption_styles()), 8)

    def test_load_prompt_unknown_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_prompt("does_not_exist")


if __name__ == "__main__":
    unittest.main()

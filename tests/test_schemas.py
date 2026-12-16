"""Contract tests for the validated domain schemas."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from video_captioning.storage import read_tasks as read_input
from video_captioning.inference import list_prompt_names
from video_captioning.schemas import (
    ANALYSIS_SCHEMAS,
    AnalysisValidationError,
    CaptionResult,
    ChronologicalAnalysis,
    ConciseFactualAnalysis,
    GenericAnalysis,
    InvalidTask,
    StructuredBreakdownAnalysis,
    VideoMetadata,
    VideoResult,
    VideoTask,
    dump_results,
    parse_tasks,
    require_valid_tasks,
    validate_analysis,
)

URL = "https://example.test/video.mp4"


class VideoTaskTests(unittest.TestCase):
    def test_valid_task_is_normalised_and_ignores_unknown_fields(self) -> None:
        task = VideoTask.model_validate(
            {"task_id": " v1 ", "video_url": f" {URL} ", "styles": [" formal "], "note": "x"}
        )
        self.assertEqual((task.task_id, task.video_url, task.styles), ("v1", URL, ["formal"]))
        self.assertIsNone(VideoTask(task_id="v2", video_url=URL).styles)

    def test_rejects_unsafe_or_malformed_fields(self) -> None:
        invalid = [
            {"task_id": "../x", "video_url": URL},
            {"task_id": "a/b", "video_url": URL},
            {"task_id": "", "video_url": URL},
            {"task_id": 5, "video_url": URL},
            {"task_id": "v1", "video_url": "file:///etc/passwd"},
            {"task_id": "v1", "video_url": "https://"},
            {"task_id": "v1", "video_url": "https://:443/a"},
            {"task_id": "v1", "video_url": "https://bad host/a"},
            {"task_id": "v1", "video_url": "https://example.org:invalid/a"},
            {"task_id": "v1", "video_url": URL, "styles": []},
            {"task_id": "v1", "video_url": URL, "styles": ["formal", "formal"]},
            {"task_id": "v1", "video_url": URL, "styles": "formal"},
            {"task_id": "v1"},
        ]
        for record in invalid:
            with self.subTest(record=record), self.assertRaises(ValidationError):
                VideoTask.model_validate(record)

    def test_signed_url_is_kept_byte_for_byte(self) -> None:
        signed = "https://storage.example.org/b/v%2Fx.mp4?X-Goog-Signature=a%2Fb+c%3D&Expires=1"
        self.assertEqual(VideoTask(task_id="v", video_url=f"  {signed} ").video_url, signed)

    def test_duplicate_ids_are_rejected_after_normalisation(self) -> None:
        parsed = parse_tasks([
            {"task_id": "v1", "video_url": URL},
            {"task_id": "v2", "video_url": URL},
            {"task_id": " V1 ", "video_url": URL},
            {"task_id": "v2", "video_url": "nope"},
            {"task_id": "v2", "video_url": URL},
        ])
        self.assertEqual([type(p).__name__ for p in parsed], ["VideoTask", "VideoTask", "InvalidTask", "InvalidTask", "InvalidTask"])
        self.assertEqual((parsed[2].task_id, parsed[2].index), ("#2", 2))
        self.assertIn("index 0", parsed[2].error)
        self.assertIn("index 1", parsed[4].error)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            require_valid_tasks(parsed)

    def test_invalid_ids_are_not_echoed(self) -> None:
        parsed = parse_tasks([
            {"task_id": "../../etc/passwd", "video_url": URL},
            {"task_id": "x" * 500, "video_url": URL},
            {"task_id": "ok-id", "video_url": "ftp://h/v.mp4?token=SECRET"},
        ])
        self.assertEqual([p.task_id for p in parsed], ["#0", "#1", "ok-id"])
        self.assertNotIn("SECRET", parsed[2].error)
        self.assertNotIn("passwd", parsed[0].error)

    def test_parse_tasks_isolates_invalid_records_in_place(self) -> None:
        parsed = parse_tasks([
            {"task_id": "ok", "video_url": URL},
            {"task_id": "bad", "video_url": "nope"},
            {"video_url": URL},
            42,
        ])
        self.assertIsInstance(parsed[0], VideoTask)
        self.assertEqual(
            [(p.index, p.task_id) for p in parsed[1:] if isinstance(p, InvalidTask)],
            [(1, "bad"), (2, "#2"), (3, "#3")],
        )
        self.assertIn("video_url", parsed[1].error)
        with self.assertRaises(ValueError):
            parse_tasks({"task_id": "ok"})

    def test_require_valid_tasks_reports_every_problem(self) -> None:
        parsed = parse_tasks([{"task_id": "ok", "video_url": URL}, {"task_id": "bad"}])
        with self.assertRaisesRegex(ValueError, r"\[1\] bad"):
            require_valid_tasks(parsed)
        self.assertEqual(len(require_valid_tasks(parsed[:1])), 1)

    def test_read_input_validates_file_contents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tasks.json"
            path.write_text(json.dumps([{"task_id": "v1", "video_url": URL}, {}]), encoding="utf-8")
            tasks = read_input(path)
            path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_input(path)
        self.assertIsInstance(tasks[0], VideoTask)
        self.assertIsInstance(tasks[1], InvalidTask)


class VideoMetadataTests(unittest.TestCase):
    def test_rejects_negative_values_and_survives_pickling(self) -> None:
        meta = VideoMetadata(path="v.mp4", duration_sec=1.5, fps=25, frame_count=37, width=64, height=48)
        self.assertEqual(pickle.loads(pickle.dumps(meta)), meta)  # crosses the process pool
        for bad in ({"duration_sec": -1}, {"duration_sec": float("inf")}, {"fps": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                VideoMetadata(**{**meta.model_dump(), **bad})


class AnalysisTests(unittest.TestCase):
    def test_every_analysis_prompt_has_a_schema(self) -> None:
        self.assertEqual(set(list_prompt_names()), set(ANALYSIS_SCHEMAS))

    def test_chronological_prompts_share_schema_and_keep_extra_fields(self) -> None:
        data = {
            "global_scene_setting": "Street",
            "events": [{"order": "1", "key_actions": ["walks"], "camera_changes": None}],
            "mood": "calm",
        }
        for prompt in ("detailed_chronological", "detailed_chronological_frames"):
            analysis = validate_analysis(prompt, data)
            self.assertIsInstance(analysis, ChronologicalAnalysis)
            self.assertEqual(analysis.events[0].order, 1)
            self.assertEqual(analysis.model_dump(mode="json")["mood"], "calm")

    def test_prompt_specific_shapes(self) -> None:
        self.assertIsInstance(
            validate_analysis("concise_factual", {"setting": "Park", "subjects": ["dog"]}),
            ConciseFactualAnalysis,
        )
        self.assertIsInstance(
            validate_analysis("structured_breakdown", {"setting_and_environment": "Office"}),
            StructuredBreakdownAnalysis,
        )
        with self.assertRaises(AnalysisValidationError):
            validate_analysis("concise_factual", {"setting_and_environment": "Office"})

    def test_unknown_prompt_accepts_any_object_but_not_other_json(self) -> None:
        self.assertIsInstance(validate_analysis("custom", {"anything": 1}), GenericAnalysis)
        for value in ([1, 2], "text", None):
            with self.subTest(value=value), self.assertRaises(AnalysisValidationError):
                validate_analysis("custom", value)


class ResultTests(unittest.TestCase):
    def test_caption_result_requires_exactly_one_outcome(self) -> None:
        for kwargs in ({}, {"text": "a", "error": "b"}, {"text": "  "}, {"error": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                CaptionResult(style="formal", **kwargs)

    def test_status_is_derived_and_enforced(self) -> None:
        ok = CaptionResult(style="formal", text="hi")
        bad = CaptionResult(style="sarcastic", error="boom")
        self.assertEqual(VideoResult.from_captions("v", [ok]).status, "success")
        self.assertEqual(VideoResult.from_captions("v", [ok, bad]).status, "partial")
        all_failed = VideoResult.from_captions("v", [bad])
        self.assertEqual((all_failed.status, all_failed.error), ("failed", "All caption styles failed"))
        self.assertEqual(all_failed.captions, [bad])
        self.assertIsNone(VideoResult.from_captions("v", [ok, bad]).error)
        self.assertEqual(VideoResult.failure("v", "oops").status, "failed")
        invalid = [
            {"status": "success", "captions": [ok, bad]},
            {"status": "failed", "captions": [bad]},
            {"status": "failed", "captions": [bad], "error": " "},
            {"status": "success", "captions": [ok], "error": "unexpected"},
            {"status": "partial", "captions": [ok, bad], "error": "unexpected"},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                VideoResult(task_id="v", **kwargs)

    def test_dump_results_omits_unset_fields(self) -> None:
        results = [
            VideoResult.from_captions("v1", [CaptionResult(style="formal", text="hi")]),
            VideoResult.failure("v2", "boom", ["formal"]),
        ]
        self.assertEqual(dump_results(results), [
            {"task_id": "v1", "status": "success", "captions": [{"style": "formal", "text": "hi"}]},
            {
                "task_id": "v2",
                "status": "failed",
                "captions": [{"style": "formal", "error": "boom"}],
                "error": "boom",
            },
        ])


if __name__ == "__main__":
    unittest.main()

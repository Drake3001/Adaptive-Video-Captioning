import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from video_captioning.benchmarks.model import _write_report, main, process_task
from video_captioning.inference import ModelConfig
from video_captioning.inference import Prompt
from video_captioning.inference import ModelRequestError
from video_captioning.preprocessing.types import GridImage, PreprocessedVideo, VideoMetadata
from video_captioning.schemas import VideoTask

TEST_PROMPT = Prompt(name="test", system="System", user="User")


class ModelClientBenchTests(unittest.TestCase):
    @patch("video_captioning.benchmarks.model.VideoProcessor.process")
    @patch("video_captioning.benchmarks.model.resolve_video_path")
    def test_process_task_reports_pipeline_stages(
        self,
        resolve_video_path: Mock,
        preprocess_video: Mock,
    ) -> None:
        video_path = Path("videos/v1.mp4")
        resolve_video_path.return_value = video_path
        preprocess_video.return_value = _preprocess_result(["grid1", "grid2"])
        model_client = _model_client(["first response"])

        result = process_task(
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            model_client,
            Path("videos"),
            True,
            1.0,
            384,
            5.0,
            4,
            4,
            8,
            [TEST_PROMPT],
            False,
        )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["video_path"], str(video_path))
        self.assertEqual(result["counts"]["grids"], 2)
        self.assertEqual(result["counts"]["model_requests"], 1)
        self.assertEqual(result["model"]["provider"], "openrouter")
        self.assertEqual(result["outputs"][0]["prompt"], "test")
        self.assertEqual(result["outputs"][0]["grids_sent"], 2)
        self.assertNotIn("grid_index", result["outputs"][0])
        self.assertIn("elapsed_s", result["outputs"][0])
        self.assertEqual(result["outputs"][0]["response_chars"], len("first response"))
        self.assertNotIn("response", result["outputs"][0])
        self.assertIn("valid_json", result["outputs"][0])
        self.assertIn("model_request", result["timings_s"])
        model_client.chat.assert_called_once()

    @patch("video_captioning.benchmarks.model.VideoProcessor.process")
    @patch("video_captioning.benchmarks.model.resolve_video_path")
    def test_process_task_can_include_full_responses(
        self,
        resolve_video_path: Mock,
        preprocess_video: Mock,
    ) -> None:
        resolve_video_path.return_value = Path("videos/v1.mp4")
        preprocess_video.return_value = _preprocess_result(["grid1"])
        model_client = _model_client(["full response"])

        result = process_task(
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            model_client,
            Path("videos"),
            True,
            1.0,
            384,
            5.0,
            4,
            4,
            8,
            [TEST_PROMPT],
            True,
        )

        self.assertEqual(result["outputs"][0]["response"], "full response")

    @patch("video_captioning.benchmarks.model.VideoProcessor.process")
    @patch("video_captioning.benchmarks.model.resolve_video_path")
    def test_process_task_records_failure_when_model_call_fails(
        self,
        resolve_video_path: Mock,
        preprocess_video: Mock,
    ) -> None:
        resolve_video_path.return_value = Path("videos/v1.mp4")
        preprocess_video.return_value = _preprocess_result(["grid1", "grid2"])
        model_client = _model_client([ModelRequestError("model failed")])

        result = process_task(
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            model_client,
            Path("videos"),
            True,
            1.0,
            384,
            5.0,
            4,
            4,
            8,
            [TEST_PROMPT],
            False,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["outputs"]), 1)
        self.assertEqual(result["outputs"][0]["status"], "failed")
        self.assertEqual(result["outputs"][0]["grids_sent"], 2)
        self.assertIn("model failed", result["outputs"][0]["error"])

    @patch("video_captioning.benchmarks.model.VideoProcessor.process")
    @patch("video_captioning.benchmarks.model.resolve_video_path")
    def test_process_task_fails_each_prompt_when_no_grids(
        self,
        resolve_video_path: Mock,
        preprocess_video: Mock,
    ) -> None:
        resolve_video_path.return_value = Path("videos/v1.mp4")
        preprocess_video.return_value = _preprocess_result([])
        model_client = _model_client([])

        result = process_task(
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            model_client,
            Path("videos"),
            True,
            1.0,
            384,
            5.0,
            4,
            4,
            8,
            [TEST_PROMPT],
            False,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["outputs"]), 1)
        self.assertEqual(result["outputs"][0]["grids_sent"], 0)
        model_client.chat.assert_not_called()

    def test_write_report_uses_vlm_output_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = _write_report(Path(tmpdir), {"ok": True})
            self.assertTrue(report_path.is_file())

        self.assertIn("vlm_output", str(report_path))
        self.assertTrue(report_path.name.startswith("bench_"))

    @patch("video_captioning.benchmarks.model.load_prompts")
    @patch("video_captioning.benchmarks.model._write_report")
    @patch("video_captioning.benchmarks.model.process_task")
    @patch("video_captioning.benchmarks.model.create_chat_client")
    @patch("video_captioning.benchmarks.model.load_input")
    def test_main_records_failed_tasks(
        self,
        load_input: Mock,
        create_model_client: Mock,
        process_task_mock: Mock,
        write_report: Mock,
        load_prompts: Mock,
    ) -> None:
        load_input.return_value = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
        ]
        load_prompts.return_value = [TEST_PROMPT]
        create_model_client.return_value = _model_client([])
        process_task_mock.side_effect = ModelRequestError("model failed")
        write_report.return_value = Path("output/vlm_output/bench_test.json")

        main(runs=1, sequential=True)

        report = write_report.call_args.args[1]
        task = report["tasks"][0]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["task_id"], "v1")
        self.assertIn("model failed", task["error"])

    @patch("video_captioning.benchmarks.model.load_prompts")
    @patch("video_captioning.benchmarks.model._write_report")
    @patch("video_captioning.benchmarks.model.process_task")
    @patch("video_captioning.benchmarks.model.create_chat_client")
    @patch("video_captioning.benchmarks.model.load_input")
    def test_main_writes_all_tasks_when_one_fails(
        self,
        load_input: Mock,
        create_model_client: Mock,
        process_task_mock: Mock,
        write_report: Mock,
        load_prompts: Mock,
    ) -> None:
        load_input.return_value = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4"),
        ]
        load_prompts.return_value = [TEST_PROMPT]
        create_model_client.return_value = _model_client([])
        process_task_mock.side_effect = [
            {
                "task_id": "v1",
                "status": "ok",
                "timings_s": {"total": 1.0},
                "counts": {"grids": 1, "model_requests": 1},
            },
            ModelRequestError("model failed"),
        ]
        write_report.return_value = Path("output/vlm_output/bench_test.json")

        main(runs=1, sequential=True)

        report = write_report.call_args.args[1]
        tasks = report["tasks"]
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0]["status"], "ok")
        self.assertEqual(tasks[1]["status"], "failed")
        self.assertIn("model failed", tasks[1]["error"])

    @patch("video_captioning.benchmarks.model.load_prompts")
    @patch("video_captioning.benchmarks.model._write_report")
    @patch("video_captioning.benchmarks.model._run_parallel_benchmark")
    @patch("video_captioning.benchmarks.model.load_model_config")
    @patch("video_captioning.benchmarks.model.load_input")
    def test_main_uses_parallel_path_by_default(
        self,
        load_input: Mock,
        create_model_client: Mock,
        run_parallel_bench: Mock,
        write_report: Mock,
        load_prompts: Mock,
    ) -> None:
        load_input.return_value = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
        ]
        load_prompts.return_value = [TEST_PROMPT]
        create_model_client.return_value = _model_client([]).config
        run_parallel_bench.return_value = [
            {
                "task_id": "v1",
                "status": "ok",
                "timings_s": {"total": 1.0},
                "counts": {"grids": 1, "model_requests": 1},
            }
        ]
        write_report.return_value = Path("output/vlm_output/bench_test.json")

        main(runs=1)

        run_parallel_bench.assert_awaited_once()
        self.assertEqual(run_parallel_bench.await_args.kwargs["preprocessing"].sampling.method, "adaptive")
        report = write_report.call_args.args[1]
        self.assertFalse(report["params"]["sequential"])
        self.assertIn("parallelism", report["params"])


def _model_client(responses: list[str]) -> Mock:
    """Stands in for ChatClient; usable as a context manager like the real one."""
    client = MagicMock()
    client.__enter__.return_value = client
    client.config = ModelConfig(
        provider="openrouter",
        api_key="secret",
        model="vision/test",
        base_url="https://openrouter.ai/api/v1",
        timeout_seconds=60.0,
        temperature=0.7,
        max_tokens=512,
    )
    client.chat.side_effect = responses
    return client


def _preprocess_result(grids_b64: list[str]) -> PreprocessedVideo:
    grids = [
        GridImage(
            b64=b64,
            frame_count=8,
            capacity=16,
            empty_cells=8,
            cols=4,
            rows=4,
            width_px=512,
            height_px=512,
        )
        for b64 in grids_b64
    ]
    return PreprocessedVideo(
        upload_mode="grid",
        metadata=VideoMetadata(
            path="videos/v1.mp4",
            duration_sec=6.0,
            fps=25.0,
            frame_count=150,
            width=1920,
            height=1080,
        ),
        sampled_count=6,
        post_pruned_count=6,
        grids=grids,
        frame_timestamps=[0.0],
        frames_b64=[],
    )

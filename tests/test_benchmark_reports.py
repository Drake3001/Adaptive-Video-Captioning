"""Benchmark reports identify tasks by ``task_id`` only: no video URLs or secrets."""

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from test_model_client_bench import TEST_PROMPT, _model_client, _preprocess_result

from video_captioning.benchmarks import model as model_bench
from video_captioning.benchmarks import preprocessing as preprocessing_bench
from video_captioning.models.types import ModelRequestError
from video_captioning.preprocessing import PreprocessingError
from video_captioning.schemas import VideoTask

SIGNED_URL = "https://cdn.private.test/v1.mp4?X-Amz-Signature=SIGNATURE_SECRET&token=TOKEN_SECRET"
# Error messages may keep a redacted ``scheme://host/…``; never the path, query or key.
SECRETS = ("video_url", "v1.mp4?", "SIGNATURE_SECRET", "TOKEN_SECRET", "secret")


def _task() -> VideoTask:
    return VideoTask(task_id="v1", video_url=SIGNED_URL)


class BenchmarkReportTests(unittest.TestCase):
    def assert_clean(self, record: object, *, url_in_error: bool = False) -> None:
        dumped = json.dumps(record)
        for needle in SECRETS if url_in_error else (*SECRETS, "cdn.private.test"):
            self.assertNotIn(needle, dumped)

    @patch("video_captioning.benchmarks.preprocessing.VideoProcessor.process")
    @patch("video_captioning.benchmarks.preprocessing.resolve_video_path")
    def test_preprocessing_bench_success(self, resolve: Mock, process: Mock) -> None:
        resolve.return_value = Path("videos/v1.mp4")
        process.return_value = _preprocess_result(["grid"])

        record = preprocessing_bench.process_task(
            _task(), Path("videos"), True, 1.0, 384, 5.0, 4, 4, 8
        )

        self.assertEqual(record["task_id"], "v1")
        self.assertEqual(record["status"], "ok")
        self.assert_clean(record)

    @patch("video_captioning.benchmarks.preprocessing._write_report")
    @patch("video_captioning.benchmarks.preprocessing.process_task")
    @patch("video_captioning.benchmarks.preprocessing.load_input")
    def test_preprocessing_bench_failure(
        self, load_input: Mock, process_task: Mock, write_report: Mock
    ) -> None:
        load_input.return_value = [_task()]
        process_task.side_effect = PreprocessingError(f"Could not open {SIGNED_URL}")
        write_report.return_value = Path("output/report.json")

        preprocessing_bench.main(runs=1)

        record = write_report.call_args.args[1]["tasks"][0]
        self.assertEqual((record["task_id"], record["status"]), ("v1", "failed"))
        self.assert_clean(write_report.call_args.args[1], url_in_error=True)

    @patch("video_captioning.benchmarks.model.VideoProcessor.process")
    @patch("video_captioning.benchmarks.model.resolve_video_path")
    def test_model_bench_sequential_success(self, resolve: Mock, process: Mock) -> None:
        resolve.return_value = Path("videos/v1.mp4")
        process.return_value = _preprocess_result(["grid"])

        record = model_bench.process_task(
            _task(), _model_client(["{}"]), Path("videos"), True,
            1.0, 384, 5.0, 4, 4, 8, [TEST_PROMPT], False,
        )

        self.assertEqual(record["task_id"], "v1")
        self.assert_clean(record)

    @patch("video_captioning.benchmarks.model.load_prompts")
    @patch("video_captioning.benchmarks.model._write_report")
    @patch("video_captioning.benchmarks.model.process_task")
    @patch("video_captioning.benchmarks.model.create_model_client")
    @patch("video_captioning.benchmarks.model.load_input")
    def test_model_bench_sequential_failure(
        self,
        load_input: Mock,
        create_model_client: Mock,
        process_task: Mock,
        write_report: Mock,
        load_prompts: Mock,
    ) -> None:
        load_input.return_value = [_task()]
        load_prompts.return_value = [TEST_PROMPT]
        create_model_client.return_value = _model_client([])
        process_task.side_effect = ModelRequestError(f"failed for {SIGNED_URL}")
        write_report.return_value = Path("output/report.json")

        model_bench.main(runs=1, sequential=True)

        report = write_report.call_args.args[1]
        self.assertEqual(report["tasks"][0]["status"], "failed")
        self.assert_clean(report["tasks"], url_in_error=True)

    def test_model_bench_parallel_success_and_failure(self) -> None:
        client = _model_client([])
        client.generate_from_frame_grids = AsyncMock(return_value="{}")
        workers = Mock()
        workers.download = AsyncMock(return_value=Path("videos/v1.mp4"))
        workers.preprocess = AsyncMock(return_value=_preprocess_result(["grid"]))
        workers.inference_slots = asyncio.Semaphore(1)

        record = asyncio.run(
            model_bench.run_model_benchmark_task(
                _task(),
                model_client=client,
                videos_dir=Path("videos"),
                skip_download=True,
                prompts=[TEST_PROMPT],
                include_responses=False,
                workers=workers,
                preprocessing=preprocessing_bench.benchmark_preprocessing_config("adaptive"),
            )
        )
        self.assertEqual(record["task_id"], "v1")
        self.assert_clean(record)

        failure = model_bench._handle_bench_task_error(
            _task(), ModelRequestError(f"failed for {SIGNED_URL}"), client.config
        )
        self.assertEqual((failure["task_id"], failure["status"]), ("v1", "failed"))
        self.assert_clean(failure, url_in_error=True)


if __name__ == "__main__":
    unittest.main()

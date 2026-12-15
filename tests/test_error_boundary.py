"""Error messages and logs at the boundary must not leak URLs, payloads or secrets."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import httpx
import openai
from structlog.testing import capture_logs

from video_captioning.io.download import download_video
from video_captioning.models.types import ModelRequestError, ModelResponseError
from video_captioning.preprocessing.types import PreprocessingError
from video_captioning.workflow.errors import public_error, redact

SIGNED = "https://storage.example.org/bucket/v.mp4?X-Goog-Signature=SECRETSIG&X-Goog-Credential=abc"


def _status_error(code: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(code, request=request, text='{"error": "bad key sk-live-SECRET123"}')
    return openai.APIStatusError("bad key sk-live-SECRET123", response=response, body=None)


class PublicErrorTests(unittest.TestCase):
    def test_categories_without_raw_text(self) -> None:
        cases = [
            (HTTPError(SIGNED, 403, "Forbidden SECRETSIG", None, None), "DownloadError: HTTP 403"),
            (URLError(OSError("SECRETSIG host")), "DownloadError: network error (OSError)"),
            (TimeoutError("SECRETSIG"), "DownloadError: timeout"),
            (FileNotFoundError(f"missing {SIGNED}"), "VideoNotFound: local video file is missing"),
            (RuntimeError(f"boom {SIGNED}"), "RuntimeError"),
            (KeyError("SECRETSIG"), "KeyError"),
        ]
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                self.assertEqual(public_error(error), expected)

    def test_model_request_errors_report_status_not_payload(self) -> None:
        for cause, expected in (
            (_status_error(401), "ModelRequestError: HTTP 401 (APIStatusError)"),
            (openai.APITimeoutError(request=httpx.Request("GET", "https://x.test")), "ModelRequestError: timeout"),
        ):
            error = ModelRequestError(f"Model API request failed: {cause}")
            error.__cause__ = cause
            with self.subTest(expected=expected):
                self.assertEqual(public_error(error), expected)
                self.assertNotIn("SECRET", public_error(error))

    def test_own_messages_are_redacted_and_truncated(self) -> None:
        message = public_error(PreprocessingError(f"ffprobe failed for {SIGNED}: Bearer abc.def " + "x" * 500))
        self.assertTrue(message.startswith("PreprocessingError: ffprobe failed for https://storage.example.org/…"))
        self.assertNotIn("SECRETSIG", message)
        self.assertNotIn("abc.def", message)
        self.assertLessEqual(len(message), 320)
        self.assertEqual(
            public_error(ModelResponseError("no JSON; api_key=sk-abcdef123456")),
            "ModelResponseError: no JSON; [REDACTED]",
        )

    def test_redact_masks_common_secret_shapes(self) -> None:
        text = redact("token=abc fw_ABCDEFGH123 sk-or-v1-0123456789 https://h.test/p?q=1")
        for secret in ("abc", "fw_ABCDEFGH123", "sk-or-v1-0123456789", "q=1", "/p"):
            self.assertNotIn(secret, text)
        self.assertIn("https://h.test/…", text)


class DownloadLoggingTests(unittest.TestCase):
    def test_logs_host_only_and_requests_the_exact_url(self) -> None:
        opened: list[str] = []

        def fake_urlopen(url: str):
            opened.append(url)
            return io.BytesIO(b"video-bytes")

        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir, capture_logs() as logs:
            with patch("video_captioning.io.download.urlopen", fake_urlopen):
                path = download_video(SIGNED, videos_dir=Path(tmpdir), filename="v1.mp4")
            self.assertEqual(path.read_bytes(), b"video-bytes")

        self.assertEqual(opened, [SIGNED])
        self.assertTrue(logs)
        self.assertNotIn("SECRETSIG", repr(logs))
        self.assertNotIn("/bucket/", repr(logs))
        self.assertEqual(logs[0]["host"], "storage.example.org")


if __name__ == "__main__":
    unittest.main()

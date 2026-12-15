"""SDK clients (OpenAI SDK mocked), configuration resolution and message building."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from video_captioning.inference import (
    AsyncChatClient,
    ChatClient,
    ModelConfigError,
    ModelRequestError,
    ModelResponseError,
    ModelSettings,
    create_async_chat_client,
    create_chat_client,
    load_model_config,
)
from video_captioning.inference.messages import (
    build_frame_grids_context,
    build_frame_grids_messages,
    build_image_messages,
    build_individual_frames_messages,
)
SAMPLE_GRIDS_META = [
    {
        "frame_count": 10,
        "cols": 4,
        "rows": 4,
        "empty_cells": 6,
        "width_px": 512,
        "height_px": 512,
    },
    {
        "frame_count": 4,
        "cols": 4,
        "rows": 4,
        "empty_cells": 12,
        "width_px": 512,
        "height_px": 384,
    },
]


class ModelConfigTests(unittest.TestCase):
    def test_missing_api_key_raises_clear_error(self) -> None:
        with patch.dict(os.environ, {"MODEL_PROVIDER": "openrouter", "OPENROUTER_MODEL": "test"}, clear=True):
            with self.assertRaisesRegex(ModelConfigError, "OPENROUTER_API_KEY"):
                load_model_config(settings=ModelSettings(_env_file=None))

    def test_unknown_provider_raises_clear_error(self) -> None:
        with patch.dict(os.environ, {"MODEL_PROVIDER": "unknown"}, clear=True):
            with self.assertRaisesRegex(ModelConfigError, "Unsupported model provider"):
                load_model_config(settings=ModelSettings(_env_file=None))


def _settings(**env: str) -> ModelSettings:
    with patch.dict(os.environ, env, clear=True):
        return ModelSettings(_env_file=None)


class ModelSettingsTests(unittest.TestCase):
    def test_whitespace_only_values_count_as_unset_and_are_stripped(self) -> None:
        settings = _settings(
            MODEL_BASE_URL="   ",
            MODEL_PROVIDER=" Fireworks ",
            FIREWORKS_MODEL="  accounts/x/models/y  ",
            FIREWORKS_API_KEY=" fw-key ",
        )
        self.assertIsNone(settings.model_base_url)
        self.assertEqual(settings.model_provider, "fireworks")
        self.assertEqual(settings.model_for("fireworks"), "accounts/x/models/y")
        config = load_model_config(settings=settings)
        self.assertEqual(config.base_url, "https://api.fireworks.ai/inference/v1")
        self.assertEqual(config.api_key, "fw-key")

    def test_base_url_is_stripped(self) -> None:
        settings = _settings(MODEL_BASE_URL="  https://proxy.test/v1/  ", OPENROUTER_API_KEY="k")
        config = load_model_config(model="m", settings=settings)
        self.assertEqual(config.base_url, "https://proxy.test/v1")

    def test_blank_provider_falls_back_to_default(self) -> None:
        self.assertEqual(_settings(MODEL_PROVIDER="  ").model_provider, "openrouter")

    def test_blank_explicit_values_fall_back_to_settings(self) -> None:
        settings = _settings(OPENROUTER_API_KEY="k", OPENROUTER_MODEL="env-model")
        config = load_model_config(provider=" ", model="  ", base_url=" ", settings=settings)
        self.assertEqual((config.provider, config.model), ("openrouter", "env-model"))
        self.assertEqual(config.base_url, "https://openrouter.ai/api/v1")

    def test_non_finite_numbers_are_rejected(self) -> None:
        for name, value in (
            ("MODEL_TIMEOUT_SECONDS", "inf"),
            ("MODEL_TIMEOUT_SECONDS", "nan"),
            ("MODEL_TEMPERATURE", "nan"),
            ("MODEL_TEMPERATURE", "-inf"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                _settings(**{name: value})

    def test_api_key_is_not_in_repr(self) -> None:
        config = load_model_config(api_key="sk-SECRET", model="m", settings=_settings())
        self.assertNotIn("sk-SECRET", repr(config))


class ChatClientTests(unittest.TestCase):
    @patch("video_captioning.inference.client.OpenAI")
    def test_openrouter_chat_request(self, openai_class: Mock) -> None:
        sdk_client = openai_class.return_value
        sdk_client.with_options.return_value = sdk_client
        sdk_client.chat.completions.create.return_value = _completion("hello")

        client = create_chat_client(
            provider="openrouter", api_key="secret", model="openai/test",
            temperature=0.2, max_tokens=123, settings=_settings(),
        )
        result = client.chat([{"role": "user", "content": "Hi"}])

        self.assertEqual(result, "hello")
        openai_class.assert_called_once_with(
            api_key="secret", base_url="https://openrouter.ai/api/v1", timeout=60.0, max_retries=2,
        )
        sdk_client.with_options.assert_called_once_with(timeout=60.0)
        sdk_client.chat.completions.create.assert_called_once_with(
            model="openai/test",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.2,
            max_tokens=123,
            stream=False,
        )

    @patch("video_captioning.inference.client.OpenAI")
    def test_per_call_overrides_and_fireworks_defaults(self, openai_class: Mock) -> None:
        sdk_client = openai_class.return_value
        sdk_client.with_options.return_value = sdk_client
        sdk_client.chat.completions.create.return_value = _completion("done")

        with create_chat_client(
            provider="fireworks", api_key="secret", model="accounts/fireworks/models/test",
            settings=_settings(),
        ) as client:
            client.chat([{"role": "user", "content": "x"}], temperature=0.0, max_tokens=5, timeout_seconds=9)

        openai_class.assert_called_once_with(
            api_key="secret", base_url="https://api.fireworks.ai/inference/v1", timeout=60.0, max_retries=2,
        )
        sdk_client.with_options.assert_called_once_with(timeout=9)
        kwargs = sdk_client.chat.completions.create.call_args.kwargs
        self.assertEqual((kwargs["temperature"], kwargs["max_tokens"]), (0.0, 5))
        sdk_client.close.assert_called_once_with()

    def test_sdk_errors_become_model_request_errors(self) -> None:
        import httpx
        import openai

        sdk = Mock()
        sdk.with_options.return_value = sdk
        sdk.chat.completions.create.side_effect = openai.APIConnectionError(
            request=httpx.Request("POST", "https://api.test/v1")
        )
        client = ChatClient(load_model_config(api_key="k", model="m", settings=_settings()), sdk_client=sdk)
        with self.assertRaises(ModelRequestError):
            client.chat([{"role": "user", "content": "x"}])

    def test_empty_messages_and_bad_responses_are_rejected(self) -> None:
        sdk = Mock()
        sdk.with_options.return_value = sdk
        sdk.chat.completions.create.return_value = SimpleNamespace(choices=[])
        client = ChatClient(load_model_config(api_key="k", model="m", settings=_settings()), sdk_client=sdk)
        with self.assertRaises(ModelRequestError):
            client.chat([])
        with self.assertRaises(ModelResponseError):
            client.chat([{"role": "user", "content": "x"}])


class AsyncChatClientTests(unittest.IsolatedAsyncioTestCase):
    @patch("video_captioning.inference.client.AsyncOpenAI")
    async def test_async_chat_request_and_close(self, async_openai_class: Mock) -> None:
        sdk_client = async_openai_class.return_value
        sdk_client.with_options.return_value = sdk_client
        sdk_client.chat.completions.create = AsyncMock(return_value=_completion("async hello"))
        sdk_client.close = AsyncMock()

        async with create_async_chat_client(
            provider="openrouter", api_key="secret", model="openai/test",
            temperature=0.2, max_tokens=123, settings=_settings(),
        ) as client:
            self.assertIsInstance(client, AsyncChatClient)
            result = await client.chat([{"role": "user", "content": "Hi"}])

        self.assertEqual(result, "async hello")
        sdk_client.chat.completions.create.assert_awaited_once_with(
            model="openai/test",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.2,
            max_tokens=123,
            stream=False,
        )
        sdk_client.close.assert_awaited_once_with()


class ModelClientMessageTests(unittest.TestCase):
    def test_build_image_messages_normalizes_raw_base64(self) -> None:
        messages = build_image_messages(
            ["abc123", "data:image/png;base64,xyz789"],
            "System",
            "Describe.",
            image_mime_type="image/png",
        )

        content = messages[1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,abc123")
        self.assertEqual(content[2]["image_url"]["url"], "data:image/png;base64,xyz789")

    def test_build_image_messages_rejects_empty_images(self) -> None:
        with self.assertRaisesRegex(ModelRequestError, "images_base64"):
            build_image_messages([], "System", "Describe.")

    def test_build_frame_grids_context_includes_each_grid(self) -> None:
        context = build_frame_grids_context(SAMPLE_GRIDS_META, image_count=2)

        self.assertIn("2 base64-encoded JPEG image(s)", context)
        self.assertIn("Image 1: 10 frame(s) in a 4x4 grid (512x512 px)", context)
        self.assertIn("Image 2: 4 frame(s) in a 4x4 grid (512x384 px)", context)
        self.assertIn("solid black", context)

    def test_individual_frames_carry_timestamps(self) -> None:
        messages = build_individual_frames_messages(
            ["f1", "f2"], "System", "Describe.", frame_timestamps=[0.0, 1.25]
        )
        text = messages[1]["content"][0]["text"]
        self.assertIn("Image 2: video frame at 1.2 seconds.", text)
        with self.assertRaisesRegex(ModelRequestError, "same length"):
            build_individual_frames_messages(["f1"], "S", "U", frame_timestamps=[])

    def test_build_frame_grids_messages_adds_all_images(self) -> None:
        messages = build_frame_grids_messages(
            ["grid1", "grid2"],
            "System",
            "Describe.",
            grids_meta=SAMPLE_GRIDS_META,
        )
        content = messages[1]["content"]

        self.assertIn("Describe.", content[0]["text"])
        self.assertEqual(len([part for part in content if part["type"] == "image_url"]), 2)


def _completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content)),
        ],
    )


PROVIDER_SECRET = "sk-live-PROVIDERSECRET"


def _provider_status_error(code: int):
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.test/v1/chat/completions")
    response = httpx.Response(code, request=request, text=f'{{"error": "{PROVIDER_SECRET}"}}')
    error_class = openai.AuthenticationError if code == 401 else openai.APIStatusError
    return error_class(
        f"Error code: {code} - {PROVIDER_SECRET}", response=response, body={"error": PROVIDER_SECRET}
    )


def _sdk(side_effect=None, result=None, *, is_async: bool = False) -> Mock:
    sdk = Mock()
    sdk.with_options.return_value = sdk
    create = AsyncMock() if is_async else Mock()
    create.side_effect = side_effect
    create.return_value = result
    sdk.chat.completions.create = create
    return sdk


class SafeErrorsAndLogsTests(unittest.IsolatedAsyncioTestCase):
    BASE_URL = "https://user:pa55word@proxy.test:8443/PATHSECRET/v1?api_key=QUERYSECRET#FRAGSECRET"
    SECRETS = (PROVIDER_SECRET, "pa55word", "PATHSECRET", "QUERYSECRET", "FRAGSECRET", "user:")

    def _config(self):
        return load_model_config(
            api_key="k", model="m", base_url=self.BASE_URL, settings=_settings()
        )

    def _assert_safe(self, error: ModelRequestError, logs) -> None:
        import traceback

        self.assertEqual(str(error), "Model API request failed: HTTP 401 (AuthenticationError)")
        self.assertEqual(error.status_code, 401)
        self.assertEqual((error.category, error.kind), ("AuthenticationError", "status"))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        formatted = "".join(traceback.format_exception(error))
        self.assertIn("ModelRequestError: Model API request failed: HTTP 401", formatted)
        self.assertNotIn("openai", formatted.split("ModelRequestError")[-1])
        self.assertNotIn("direct cause", formatted)
        self.assertNotIn("During handling", formatted)
        for secret in self.SECRETS:
            self.assertNotIn(secret, formatted)
            self.assertNotIn(secret, repr(logs))
        started = next(entry for entry in logs if entry["event"] == "model_request_started")
        self.assertEqual(started["endpoint"], "https://proxy.test:8443")

    def test_sync_status_error_traceback_and_logs_are_safe(self) -> None:
        from structlog.testing import capture_logs

        client = ChatClient(self._config(), sdk_client=_sdk(side_effect=_provider_status_error(401)))
        with capture_logs() as logs, self.assertRaises(ModelRequestError) as caught:
            client.chat([{"role": "user", "content": "x"}])
        self._assert_safe(caught.exception, logs)

    async def test_async_status_error_traceback_and_logs_are_safe(self) -> None:
        from structlog.testing import capture_logs

        sdk = _sdk(side_effect=_provider_status_error(401), is_async=True)
        client = AsyncChatClient(self._config(), sdk_client=sdk)
        with capture_logs() as logs, self.assertRaises(ModelRequestError) as caught:
            await client.chat([{"role": "user", "content": "x"}])
        self._assert_safe(caught.exception, logs)

    async def test_uncaught_error_printed_by_the_interpreter_is_safe(self) -> None:
        import io
        import sys

        client = AsyncChatClient(
            self._config(), sdk_client=_sdk(side_effect=_provider_status_error(500), is_async=True)
        )
        stream = io.StringIO()
        try:
            await client.chat([{"role": "user", "content": "x"}])
        except ModelRequestError:
            # What the default ``sys.excepthook`` prints for an uncaught error.
            import traceback

            traceback.print_exc(file=stream)
        printed = stream.getvalue()
        self.assertIn("HTTP 500 (APIStatusError)", printed)
        for secret in self.SECRETS:
            self.assertNotIn(secret, printed)

    async def test_connection_and_timeout_errors_have_safe_categories(self) -> None:
        import traceback

        import httpx
        import openai

        request = httpx.Request("POST", "https://api.test/v1?sig=QUERYSECRET")
        for cause, text, kind in (
            (openai.APITimeoutError(request=request), "timeout", "timeout"),
            (openai.APIConnectionError(message="PATHSECRET reset", request=request),
             "connection error", "connection"),
        ):
            with self.subTest(text=text):
                client = AsyncChatClient(self._config(), sdk_client=_sdk(side_effect=cause, is_async=True))
                with self.assertRaises(ModelRequestError) as caught:
                    await client.chat([{"role": "user", "content": "x"}])
                self.assertEqual(str(caught.exception), f"Model API request failed: {text}")
                self.assertEqual(caught.exception.kind, kind)
                self.assertIsNone(caught.exception.status_code)
                self.assertIsNone(caught.exception.__cause__)
                formatted = "".join(traceback.format_exception(caught.exception))
                for secret in self.SECRETS:
                    self.assertNotIn(secret, formatted)

    def test_request_failure_reason_uses_safe_fields_only(self) -> None:
        from video_captioning.inference import request_failure_reason

        failure = ModelRequestError.from_sdk_error(_provider_status_error(429))
        self.assertEqual(request_failure_reason(failure), "HTTP 429 (APIStatusError)")
        self.assertIsNone(request_failure_reason(ModelRequestError("own error")))
        # A chained SDK exception is ignored: only the safe fields are read.
        own = ModelRequestError("own error")
        own.__cause__ = _provider_status_error(401)
        self.assertIsNone(request_failure_reason(own))

    def test_safe_endpoint_keeps_scheme_host_and_port_only(self) -> None:
        from video_captioning.inference.client import safe_endpoint

        self.assertEqual(safe_endpoint(self.BASE_URL), "https://proxy.test:8443")
        self.assertEqual(safe_endpoint("http://[::1]:8000/v1?k=s"), "http://[::1]:8000")
        self.assertEqual(safe_endpoint("https://h.test/TOKEN/v1"), "https://h.test")
        self.assertEqual(safe_endpoint("https://h.test:notaport/v1"), "[invalid URL]")


class GenerationParamTests(unittest.IsolatedAsyncioTestCase):
    BAD = (
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": 2.5},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": 0},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"max_tokens": 1.5},
    )

    def test_explicit_config_values_must_be_finite_and_in_range(self) -> None:
        for bad in self.BAD:
            with self.subTest(**{k: repr(v) for k, v in bad.items()}), self.assertRaises(ModelConfigError):
                load_model_config(api_key="k", model="m", settings=_settings(), **bad)

    async def test_per_call_overrides_are_rejected_before_the_request(self) -> None:
        sdk = _sdk(result=_completion("ok"), is_async=True)
        client = AsyncChatClient(load_model_config(api_key="k", model="m", settings=_settings()), sdk_client=sdk)
        for bad in self.BAD:
            with self.subTest(**{k: repr(v) for k, v in bad.items()}), self.assertRaises(ModelRequestError):
                await client.chat([{"role": "user", "content": "x"}], **bad)
        sdk.chat.completions.create.assert_not_called()
        self.assertEqual(
            await client.chat([{"role": "user", "content": "x"}], temperature=0, max_tokens=1, timeout_seconds=0.5),
            "ok",
        )


if __name__ == "__main__":
    unittest.main()

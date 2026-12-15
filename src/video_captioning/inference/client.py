"""OpenAI-compatible chat clients: the only module that creates ``openai`` SDK clients.

``ChatModel`` is the contract the analyzer and captioner depend on, so tests and
other backends can pass any object with a matching ``chat`` coroutine.

The SDK is imported only when a client is created: importing it applies
``OPENAI_LOG`` to the ``openai``/``httpx`` loggers (and may configure the root
logger), which must not happen merely because this package was imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, Self
from urllib.parse import urlsplit

import structlog

from video_captioning.inference.config import ModelConfig, load_model_config
from video_captioning.inference.errors import ModelRequestError, ModelResponseError
from video_captioning.inference.params import check_generation_params
from video_captioning.inference.settings import ModelSettings

if TYPE_CHECKING:
    from openai import AsyncOpenAI, OpenAI

log = structlog.get_logger(__name__)

DEFAULT_MAX_RETRIES = 2

Messages = list[dict[str, Any]]


class ChatModel(Protocol):
    """Anything that answers OpenAI-style chat messages with the assistant text."""

    async def chat(
        self,
        messages: Messages,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> str: ...


def safe_endpoint(base_url: str) -> str:
    """``scheme://host[:port]`` of ``base_url``. Path, query, fragment and
    userinfo are dropped: proxies and gateways put tokens in any of them."""
    try:
        parts = urlsplit(base_url)
        port = f":{parts.port}" if parts.port is not None else ""
    except ValueError:
        return "[invalid URL]"
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{port}"


class _ClientBase:
    def __init__(self, config: ModelConfig) -> None:
        import openai

        self.config = config
        self._sdk = openai
        self._sdk_error: type[Exception] = openai.OpenAIError

    def _request(
        self,
        messages: Messages,
        temperature: float | None,
        max_tokens: int | None,
        timeout_seconds: float | None,
    ) -> tuple[dict[str, Any], float]:
        if not messages:
            raise ModelRequestError("messages must contain at least one message")
        check_generation_params(temperature, max_tokens, timeout_seconds)
        log.info(
            "model_request_started",
            provider=self.config.provider,
            model=self.config.model,
            endpoint=safe_endpoint(self.config.base_url),
        )
        params = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        timeout = self.config.timeout_seconds if timeout_seconds is None else timeout_seconds
        return params, timeout

    def _completed(self, response: Any) -> str:
        content = _extract_message_content(response)
        log.info("model_request_completed", provider=self.config.provider, model=self.config.model)
        return content


class AsyncChatClient(_ClientBase):
    """Async client for one configured provider/model. Close it with ``aclose`` or
    ``async with``; it owns its HTTP connection pool."""

    def __init__(self, config: ModelConfig, *, sdk_client: AsyncOpenAI | None = None) -> None:
        super().__init__(config)
        self._client = sdk_client or self._sdk.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=DEFAULT_MAX_RETRIES,
        )

    async def chat(
        self,
        messages: Messages,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        params, timeout = self._request(messages, temperature, max_tokens, timeout_seconds)
        try:
            response = await self._client.with_options(timeout=timeout).chat.completions.create(
                **params
            )
        except self._sdk_error as error:
            failure = ModelRequestError.from_sdk_error(error)
        else:
            return self._completed(response)
        # Raised outside the except block: the SDK exception is neither cause nor context.
        raise failure from None

    async def aclose(self) -> None:
        await self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


class ChatClient(_ClientBase):
    """Blocking variant of :class:`AsyncChatClient` (used by sequential benchmarks)."""

    def __init__(self, config: ModelConfig, *, sdk_client: OpenAI | None = None) -> None:
        super().__init__(config)
        self._client = sdk_client or self._sdk.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=DEFAULT_MAX_RETRIES,
        )

    def chat(
        self,
        messages: Messages,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> str:
        params, timeout = self._request(messages, temperature, max_tokens, timeout_seconds)
        try:
            response = self._client.with_options(timeout=timeout).chat.completions.create(**params)
        except self._sdk_error as error:
            failure = ModelRequestError.from_sdk_error(error)
        else:
            return self._completed(response)
        # Raised outside the except block: the SDK exception is neither cause nor context.
        raise failure from None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def create_async_chat_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    *,
    settings: ModelSettings | None = None,
) -> AsyncChatClient:
    """Async client from explicit values, falling back to :class:`ModelSettings`."""
    return AsyncChatClient(
        load_model_config(
            provider, api_key, model, base_url, timeout_seconds, temperature, max_tokens,
            settings=settings,
        )
    )


def create_chat_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    *,
    settings: ModelSettings | None = None,
) -> ChatClient:
    """Blocking client from explicit values, falling back to :class:`ModelSettings`."""
    return ChatClient(
        load_model_config(
            provider, api_key, model, base_url, timeout_seconds, temperature, max_tokens,
            settings=settings,
        )
    )


def _extract_message_content(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise ModelResponseError(
            "Model API response is missing choices[0].message.content"
        ) from error
    if not isinstance(content, str):
        raise ModelResponseError("Model API response content must be a string")
    return content

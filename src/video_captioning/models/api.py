from typing import Any

from video_captioning.models.client import AsyncModelClient, ModelClient
from video_captioning.models.config import load_model_config
from video_captioning.models.messages import DEFAULT_IMAGE_MIME_TYPE


def create_model_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ModelClient:
    """Create a model client from explicit overrides and environment config."""
    config = load_model_config(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return ModelClient(config)


def create_async_model_client(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncModelClient:
    """Create an async model client from explicit overrides and environment config."""
    config = load_model_config(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return AsyncModelClient(config)


def chat(
    messages: list[dict[str, Any]],
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Send OpenAI-compatible chat messages to the configured provider."""
    client = create_model_client(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return client.chat(messages)


def generate_text(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Generate text from a system prompt and a user prompt."""
    client = create_model_client(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return client.generate_text(system_prompt, user_prompt)


def generate_from_image_base64(
    image_base64: str,
    system_prompt: str,
    user_prompt: str,
    *,
    image_mime_type: str = DEFAULT_IMAGE_MIME_TYPE,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Generate text from a prompt and one base64-encoded image."""
    client = create_model_client(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return client.generate_from_image_base64(
        image_base64,
        system_prompt,
        user_prompt,
        image_mime_type=image_mime_type,
    )


def generate_from_images_base64(
    images_base64: list[str],
    system_prompt: str,
    user_prompt: str,
    *,
    image_mime_type: str = DEFAULT_IMAGE_MIME_TYPE,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Generate text from a prompt and one or more base64-encoded images."""
    client = create_model_client(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return client.generate_from_images_base64(
        images_base64,
        system_prompt,
        user_prompt,
        image_mime_type=image_mime_type,
    )


def generate_from_frame_grids(
    grids_base64: list[str],
    system_prompt: str,
    user_prompt: str,
    *,
    grids_meta: list[dict[str, int]],
    image_mime_type: str = DEFAULT_IMAGE_MIME_TYPE,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Generate text from one or more base64 grid images in a single message."""
    client = create_model_client(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return client.generate_from_frame_grids(
        grids_base64,
        system_prompt,
        user_prompt,
        grids_meta=grids_meta,
        image_mime_type=image_mime_type,
    )

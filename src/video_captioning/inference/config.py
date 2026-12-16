"""Resolve a model client configuration from explicit values and :class:`ModelSettings`."""

from dataclasses import dataclass, field

from video_captioning.inference.errors import ModelConfigError
from video_captioning.inference.params import check_generation_params
from video_captioning.inference.settings import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROVIDER,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    ModelSettings,
)

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_PROVIDER",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TIMEOUT_SECONDS",
    "PROVIDER_DEFAULTS",
    "SUPPORTED_PROVIDERS",
    "ModelConfig",
    "ModelConfigError",
    "load_model_config",
]

PROVIDER_DEFAULTS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
    },
    "fireworks": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key_env": "FIREWORKS_API_KEY",
        "model_env": "FIREWORKS_MODEL",
    },
}
SUPPORTED_PROVIDERS = tuple(sorted(PROVIDER_DEFAULTS))


def _clean(value: str | None) -> str | None:
    """Explicit string values: surrounding whitespace stripped, blank means unset."""
    return value.strip() or None if isinstance(value, str) else value


@dataclass(frozen=True)
class ModelConfig:
    """Resolved settings of one model client; ``api_key`` is never shown in ``repr``."""

    provider: str
    api_key: str = field(repr=False)
    model: str
    base_url: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS


def load_model_config(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    *,
    settings: ModelSettings | None = None,
) -> ModelConfig:
    """Combine explicit values with environment settings; explicit values win."""
    settings = settings or ModelSettings.load()
    provider, api_key, model, base_url = map(_clean, (provider, api_key, model, base_url))
    check_generation_params(temperature, max_tokens, timeout_seconds, error=ModelConfigError)

    provider_name = (provider or settings.model_provider or DEFAULT_PROVIDER).lower()
    provider_defaults = PROVIDER_DEFAULTS.get(provider_name)
    if provider_defaults is None:
        raise ModelConfigError(
            f"Unsupported model provider '{provider_name}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    secret = settings.api_key_for(provider_name)
    resolved_api_key = api_key or (secret.get_secret_value() if secret else None)
    if not resolved_api_key:
        raise ModelConfigError(
            f"Missing API key. Set {provider_defaults['api_key_env']} in the environment "
            "or credentials/.env"
        )

    resolved_model = model or settings.model_for(provider_name)
    if not resolved_model:
        raise ModelConfigError(
            f"Missing model name. Set it in the pipeline config or {provider_defaults['model_env']}"
        )

    resolved_base_url = base_url or settings.model_base_url or provider_defaults["base_url"]

    return ModelConfig(
        provider=provider_name,
        api_key=resolved_api_key,
        model=resolved_model,
        base_url=resolved_base_url.rstrip("/"),
        timeout_seconds=timeout_seconds
        if timeout_seconds is not None
        else settings.model_timeout_seconds,
        temperature=temperature if temperature is not None else settings.model_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.model_max_tokens,
    )

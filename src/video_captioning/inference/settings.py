"""Environment-backed model settings and secrets (pydantic-settings).

Values come from the process environment and, as a fallback, ``credentials/.env``.
Process environment variables win over the dotenv file; empty values count as unset.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import find_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROVIDER = "openrouter"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 512
DOTENV_FILENAME = "credentials/.env"


def default_env_file() -> Path | None:
    """Locate ``credentials/.env`` above the package (source checkout) or the CWD."""
    found = find_dotenv(filename=DOTENV_FILENAME) or find_dotenv(
        filename=DOTENV_FILENAME, usecwd=True
    )
    return Path(found) if found else None


class ModelSettings(BaseSettings):
    """Provider credentials and client fallbacks read from the environment."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        protected_namespaces=(),
        allow_inf_nan=False,
    )

    model_provider: str | None = DEFAULT_PROVIDER
    model_base_url: str | None = None
    model_timeout_seconds: float = Field(DEFAULT_TIMEOUT_SECONDS, gt=0)
    model_temperature: float = Field(DEFAULT_TEMPERATURE, ge=0, le=2)
    model_max_tokens: int = Field(DEFAULT_MAX_TOKENS, gt=0)

    openrouter_api_key: SecretStr | None = None
    openrouter_model: str | None = None
    fireworks_api_key: SecretStr | None = None
    fireworks_model: str | None = None

    @field_validator("model_provider", "model_base_url", "openrouter_model", "fireworks_model", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Strip surrounding whitespace; whitespace-only values count as unset."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("model_provider", mode="after")
    @classmethod
    def _normalise_provider(cls, value: str | None) -> str:
        return (value or DEFAULT_PROVIDER).lower()

    @field_validator("openrouter_api_key", "fireworks_api_key")
    @classmethod
    def _strip_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        return SecretStr(stripped) if stripped else None

    @classmethod
    def load(cls, env_file: Path | None = None) -> ModelSettings:
        """Read the environment plus ``env_file`` (default: discovered ``credentials/.env``)."""
        return cls(_env_file=env_file or default_env_file())

    def api_key_for(self, provider: str) -> SecretStr | None:
        return getattr(self, f"{provider}_api_key", None)

    def model_for(self, provider: str) -> str | None:
        value = getattr(self, f"{provider}_model", None)
        return value if isinstance(value, str) else None

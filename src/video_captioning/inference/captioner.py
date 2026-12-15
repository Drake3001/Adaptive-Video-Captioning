"""Styled captions from a validated video analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from video_captioning.inference.client import ChatModel
from video_captioning.inference.messages import build_text_messages
from video_captioning.inference.parsing import format_json_for_prompt
from video_captioning.inference.prompts import load_caption_template

VIDEO_JSON_PLACEHOLDER = "[INSERT_VIDEO_JSON_HERE]"
DEFAULT_CAPTION_SYSTEM_PROMPT = (
    "You generate styled video captions from factual JSON input. "
    "Respond with one continuous plain-text paragraph only: no line breaks, "
    "no JSON, no markdown, and no quotation marks around names or objects."
)
DEFAULT_CAPTION_TEMPERATURE = 0.7
CREATIVE_CAPTION_TEMPERATURE = 1.0
CREATIVE_CAPTION_STYLES = frozenset({"humorous_non_tech", "humorous_tech", "sarcastic"})


def caption_temperature_for_style(style: str) -> float:
    """Default generation temperature of a caption style."""
    if style in CREATIVE_CAPTION_STYLES:
        return CREATIVE_CAPTION_TEMPERATURE
    return DEFAULT_CAPTION_TEMPERATURE


def build_caption_prompt(style: str, video_analysis: Any) -> str:
    """Insert the analysis JSON into the caption template of ``style``."""
    template = load_caption_template(style)
    if VIDEO_JSON_PLACEHOLDER not in template:
        raise ValueError(f"Caption prompt '{style}' must contain {VIDEO_JSON_PLACEHOLDER}")
    if isinstance(video_analysis, BaseModel):
        video_analysis = video_analysis.model_dump(mode="json")
    return template.replace(VIDEO_JSON_PLACEHOLDER, format_json_for_prompt(video_analysis))


@dataclass(frozen=True)
class StyleModel:
    """The model that writes one style, plus per-style generation overrides.

    ``temperature=None`` uses the style default (creative styles run hotter);
    ``max_tokens``/``timeout_seconds`` of ``None`` keep the client's values.
    """

    model: ChatModel
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None


class Captioner:
    """Writes captions for the styles it has a model for."""

    def __init__(self, styles: Mapping[str, StyleModel]) -> None:
        self._styles = dict(styles)

    @property
    def styles(self) -> list[str]:
        return list(self._styles)

    def supports(self, style: str) -> bool:
        return style in self._styles

    async def caption(self, analysis: BaseModel | Mapping[str, Any], style: str) -> str:
        """Caption text; raises ``KeyError`` for an unsupported style and the
        client's errors (e.g. ``ModelRequestError``) for failed requests."""
        target = self._styles[style]
        temperature = target.temperature
        return await target.model.chat(
            build_text_messages(DEFAULT_CAPTION_SYSTEM_PROMPT, build_caption_prompt(style, analysis)),
            temperature=caption_temperature_for_style(style) if temperature is None else temperature,
            max_tokens=target.max_tokens,
            timeout_seconds=target.timeout_seconds,
        )

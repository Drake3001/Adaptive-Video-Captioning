"""Packaged Markdown prompts: analysis prompts (``# System``/``# User``) and
caption templates (one file per style with a JSON placeholder)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from video_captioning.inference.prompts.resources import markdown_names, prompt_directory

PROMPTS_DIR = prompt_directory("video_analysis")
CAPTION_PROMPTS_DIR = prompt_directory("caption_generation")

_SECTION_RE = re.compile(r"^#\s*(System|User)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Prompt:
    """An analysis prompt: system and user message text."""

    name: str
    system: str
    user: str


def _parse(text: str) -> tuple[str, str]:
    matches = list(_SECTION_RE.finditer(text))
    if len(matches) < 2:
        raise ValueError("Prompt file must contain '# System' and '# User' sections")

    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1).lower()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[start:end].strip()

    system = sections.get("system", "")
    user = sections.get("user", "")
    if not system or not user:
        raise ValueError("Prompt file must contain non-empty '# System' and '# User' sections")
    return system, user


def list_prompt_names() -> list[str]:
    return markdown_names(PROMPTS_DIR)


def load_prompt(name: str) -> Prompt:
    names = list_prompt_names()
    if name not in names:
        available = ", ".join(names) or "(none)"
        raise FileNotFoundError(f"Unknown prompt '{name}'. Available: {available}")
    path = PROMPTS_DIR.joinpath(f"{name}.md")
    system, user = _parse(path.read_text(encoding="utf-8"))
    return Prompt(name=name, system=system, user=user)


def load_prompts(names: list[str] | None = None) -> list[Prompt]:
    return [load_prompt(n) for n in (names or list_prompt_names())]


def list_caption_styles() -> list[str]:
    """Names of the packaged caption styles."""
    return markdown_names(CAPTION_PROMPTS_DIR)


def load_caption_template(style: str) -> str:
    """Raw caption template of ``style``."""
    styles = list_caption_styles()
    if style not in styles:
        available = ", ".join(styles) or "(none)"
        raise FileNotFoundError(f"Unknown caption style '{style}'. Available: {available}")
    return CAPTION_PROMPTS_DIR.joinpath(f"{style}.md").read_text(encoding="utf-8")

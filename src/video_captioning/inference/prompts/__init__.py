"""Prompt resources shipped inside the package (work from a wheel, any CWD)."""

from video_captioning.inference.prompts.loader import (
    Prompt,
    list_caption_styles,
    list_prompt_names,
    load_caption_template,
    load_prompt,
    load_prompts,
)

__all__ = [
    "Prompt",
    "list_caption_styles",
    "list_prompt_names",
    "load_caption_template",
    "load_prompt",
    "load_prompts",
]

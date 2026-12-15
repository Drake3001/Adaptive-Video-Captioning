"""Structured visual analysis of a preprocessed video with a vision-language model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol

from video_captioning.inference.client import ChatModel
from video_captioning.inference.messages import (
    build_frame_grids_messages,
    build_individual_frames_messages,
)
from video_captioning.inference.parsing import parse_json_from_model_response
from video_captioning.inference.prompts import Prompt, list_prompt_names, load_prompt
from video_captioning.schemas import VideoAnalysis, validate_analysis

FRAME_PROMPT_VARIANTS = {"detailed_chronological": "detailed_chronological_frames"}
"""Prompts with a dedicated variant for individual frames (``upload_mode: frames``)."""


class EncodedVideo(Protocol):
    """What the analyzer needs from a preprocessed video (``PreprocessedVideo`` fits)."""

    @property
    def upload_mode(self) -> Literal["grid", "frames"]: ...
    @property
    def grids_b64(self) -> Sequence[str]: ...
    @property
    def grids_meta(self) -> Sequence[dict[str, int]]: ...
    @property
    def frames_b64(self) -> Sequence[str]: ...
    @property
    def frame_timestamps(self) -> Sequence[float]: ...


def analysis_prompt_name(prompt: str, upload_mode: Literal["grid", "frames"]) -> str:
    """The prompt actually used: frames mode switches to a frames variant if there is one."""
    if upload_mode == "frames":
        return FRAME_PROMPT_VARIANTS.get(prompt, prompt)
    return prompt


class VideoAnalyzer:
    """Sends grids (with layout) or frames (with timestamps), parses the JSON reply
    and validates it against the schema of the prompt that was used."""

    def __init__(self, model: ChatModel, prompt: str = "detailed_chronological") -> None:
        if prompt not in list_prompt_names():
            load_prompt(prompt)  # raises FileNotFoundError listing the available prompts
        self.model = model
        self.prompt = prompt

    def prompt_for(self, upload_mode: Literal["grid", "frames"]) -> Prompt:
        return load_prompt(analysis_prompt_name(self.prompt, upload_mode))

    async def analyze(self, video: EncodedVideo) -> VideoAnalysis:
        prompt = self.prompt_for(video.upload_mode)
        if video.upload_mode == "frames":
            messages = build_individual_frames_messages(
                list(video.frames_b64),
                prompt.system,
                prompt.user,
                frame_timestamps=list(video.frame_timestamps),
            )
        else:
            messages = build_frame_grids_messages(
                list(video.grids_b64),
                prompt.system,
                prompt.user,
                grids_meta=list(video.grids_meta),
            )
        response = await self.model.chat(messages)
        return validate_analysis(prompt.name, parse_json_from_model_response(response))

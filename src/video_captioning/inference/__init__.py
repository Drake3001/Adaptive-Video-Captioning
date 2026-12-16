"""Model access for video analysis and caption writing.

Public API:

- ``VideoAnalyzer`` — preprocessed video -> validated ``VideoAnalysis``.
- ``Captioner`` / ``StyleModel`` — analysis -> caption text per style.
- ``AsyncChatClient`` / ``ChatClient`` and their factories — OpenAI-compatible
  SDK clients configured from explicit values and ``ModelSettings``; the
  ``ChatModel`` protocol lets tests and other backends substitute them.
- Prompt resources, JSON parsing and the error types.

Creating a client needs an API key; prompts, parsing and validation do not.
"""

from video_captioning.inference.analyzer import (
    FRAME_PROMPT_VARIANTS,
    EncodedVideo,
    VideoAnalyzer,
    analysis_prompt_name,
)
from video_captioning.inference.captioner import (
    Captioner,
    StyleModel,
    build_caption_prompt,
    caption_temperature_for_style,
)
from video_captioning.inference.client import (
    AsyncChatClient,
    ChatClient,
    ChatModel,
    Messages,
    create_async_chat_client,
    create_chat_client,
)
from video_captioning.inference.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    SUPPORTED_PROVIDERS,
    ModelConfig,
    load_model_config,
)
from video_captioning.inference.errors import (
    ModelConfigError,
    ModelRequestError,
    ModelResponseError,
    request_failure_reason,
)
from video_captioning.inference.parsing import format_json_for_prompt, parse_json_from_model_response
from video_captioning.inference.prompts import (
    Prompt,
    list_caption_styles,
    list_prompt_names,
    load_caption_template,
    load_prompt,
    load_prompts,
)
from video_captioning.inference.settings import ModelSettings

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TIMEOUT_SECONDS",
    "FRAME_PROMPT_VARIANTS",
    "SUPPORTED_PROVIDERS",
    "AsyncChatClient",
    "Captioner",
    "ChatClient",
    "ChatModel",
    "EncodedVideo",
    "Messages",
    "ModelConfig",
    "ModelConfigError",
    "ModelRequestError",
    "ModelResponseError",
    "ModelSettings",
    "Prompt",
    "StyleModel",
    "VideoAnalyzer",
    "analysis_prompt_name",
    "build_caption_prompt",
    "caption_temperature_for_style",
    "create_async_chat_client",
    "create_chat_client",
    "format_json_for_prompt",
    "list_caption_styles",
    "list_prompt_names",
    "load_caption_template",
    "load_model_config",
    "load_prompt",
    "load_prompts",
    "parse_json_from_model_response",
    "request_failure_reason",
]

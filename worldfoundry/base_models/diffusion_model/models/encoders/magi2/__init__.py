# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2, released under the MAGI Model
# Community License Agreement v1.0.

"""MAGI-2 Qwen3.5-27B joint prompt/reference encoder and prompt enhancement."""

from .prompt_enhancement import (
    API_KEY_ENV,
    BASE_URL_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    I2V_RESPONSE_SCHEMA,
    I2V_TASK,
    MAX_OUTPUT_TOKENS,
    MODEL_ENV,
    PROMPT_DIR,
    T2V_RESPONSE_SCHEMA,
    T2V_TASK,
    LLMClient,
    OpenAICompatibleClient,
    PromptEnhancer,
    TaskSpec,
    enhance_prompt,
    render_markdown,
    to_image_url,
)
from .qwen35_joint import (
    AUDIO_PLACEHOLDER,
    FEATURE_DIM,
    FEATURE_LAYER,
    MAX_PROMPT_TOKENS,
    QWEN_MAX_VIDEO_FRAMES,
    QWEN_VIDEO_FPS,
    RULES,
    TRANSFORMERS_VERSION,
    USER_PROMPT_LABEL,
    USER_PROMPT_MARKER,
    Magi2Conditioner,
    Magi2JointTextEncoder,
    build_magi2_conditioner,
)

__all__ = [
    "API_KEY_ENV",
    "AUDIO_PLACEHOLDER",
    "BASE_URL_ENV",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "FEATURE_DIM",
    "FEATURE_LAYER",
    "I2V_RESPONSE_SCHEMA",
    "I2V_TASK",
    "MAX_OUTPUT_TOKENS",
    "MAX_PROMPT_TOKENS",
    "MODEL_ENV",
    "PROMPT_DIR",
    "QWEN_MAX_VIDEO_FRAMES",
    "QWEN_VIDEO_FPS",
    "RULES",
    "T2V_RESPONSE_SCHEMA",
    "T2V_TASK",
    "TRANSFORMERS_VERSION",
    "USER_PROMPT_LABEL",
    "USER_PROMPT_MARKER",
    "LLMClient",
    "Magi2Conditioner",
    "Magi2JointTextEncoder",
    "OpenAICompatibleClient",
    "PromptEnhancer",
    "TaskSpec",
    "build_magi2_conditioner",
    "enhance_prompt",
    "render_markdown",
    "to_image_url",
]

# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/prompt_enhancement/),
# released under the MAGI Model Community License Agreement v1.0.

"""MAGI-2 T2V/I2V prompt enhancement and JSON-to-Markdown caption rendering."""

from .enhancer import (
    API_KEY_ENV,
    BASE_URL_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    I2V_TASK,
    MAX_OUTPUT_TOKENS,
    MODEL_ENV,
    PROMPT_DIR,
    T2V_TASK,
    LLMClient,
    OpenAICompatibleClient,
    PromptEnhancer,
    TaskSpec,
    enhance_prompt,
    to_image_url,
)
from .pe_markdown import MAX_HEADING_LEVEL, render_markdown
from .pe_schemas import I2V_RESPONSE_SCHEMA, T2V_RESPONSE_SCHEMA

__all__ = [
    "API_KEY_ENV",
    "BASE_URL_ENV",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "I2V_RESPONSE_SCHEMA",
    "I2V_TASK",
    "MAX_HEADING_LEVEL",
    "MAX_OUTPUT_TOKENS",
    "MODEL_ENV",
    "PROMPT_DIR",
    "T2V_RESPONSE_SCHEMA",
    "T2V_TASK",
    "LLMClient",
    "OpenAICompatibleClient",
    "PromptEnhancer",
    "TaskSpec",
    "enhance_prompt",
    "render_markdown",
    "to_image_url",
]

# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/prompt_enhancement/enhancer.py),
# released under the MAGI Model Community License Agreement v1.0.

"""Prompt enhancement (PE) for MAGI-2 T2V and I2V inference.

Rewrites a short user prompt into the structured JSON caption expected by MAGI-2
and renders it to Markdown via :func:`.pe_markdown.render_markdown`. Subclass
:class:`LLMClient` for custom providers; the default client uses an OpenAI-compatible
endpoint configured via ``MAGI2_PE_API_KEY``, ``MAGI2_PE_BASE_URL``, and
``MAGI2_PE_MODEL``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .pe_markdown import render_markdown
from .pe_schemas import I2V_RESPONSE_SCHEMA, T2V_RESPONSE_SCHEMA

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

API_KEY_ENV, BASE_URL_ENV, MODEL_ENV = "MAGI2_PE_API_KEY", "MAGI2_PE_BASE_URL", "MAGI2_PE_MODEL"
DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MAX_OUTPUT_TOKENS = 16384


@dataclass(frozen=True)
class TaskSpec:
    """Per-task prompt-enhancement configuration (template + strict JSON schema)."""

    name: str  # "t2v" | "i2v"
    template_path: Path
    response_schema_name: str
    response_schema: dict[str, Any]
    required_top_level_keys: tuple[str, ...]


T2V_TASK = TaskSpec(
    name="t2v",
    template_path=PROMPT_DIR / "t2v.md",
    response_schema_name="T2VEnhanceResult",
    response_schema=T2V_RESPONSE_SCHEMA,
    required_top_level_keys=("global_layer", "dynamic_layer"),
)

I2V_TASK = TaskSpec(
    name="i2v",
    template_path=PROMPT_DIR / "i2v.md",
    response_schema_name="I2VEnhanceResult",
    response_schema=I2V_RESPONSE_SCHEMA,
    required_top_level_keys=(
        "global_caption",
        "reference_bank",
        "shot_timeline",
        "audio_event_timeline",
        "visible_text",
        "generation_requirements",
    ),
)


def to_image_url(image: str | Path | Image.Image) -> str:
    """Convert a PIL image or local path into a base64 data URL; pass http(s)/data URLs through."""
    if isinstance(image, (str, Path)):
        raw = str(image)
        if raw.startswith(("http://", "https://", "data:")):
            return raw
        path = Path(raw).expanduser()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(path.suffix.lower(), "image/jpeg")
        data = path.read_bytes()
    else:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        mime, data = "image/jpeg", buffer.getvalue()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


class LLMClient(ABC):
    """LLM transport consumed by :class:`PromptEnhancer`."""

    @abstractmethod
    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """Minimal OpenAI-compatible client (imports ``openai`` lazily)."""

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 180.0) -> None:
        import openai

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        completions: Any = self.client.chat.completions
        response = completions.create(messages=messages, **kwargs)
        return response.choices[0].message.content or ""


class PromptEnhancer:
    """Run the MAGI-2 T2V / I2V prompt-enhancement pipeline against an :class:`LLMClient`."""

    def __init__(
        self,
        client: LLMClient,
        model: str = DEFAULT_MODEL,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> None:
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def enhance(self, prompt: str, image: str | Path | Image.Image | None = None) -> str:
        task = I2V_TASK if image is not None else T2V_TASK
        pe_prompt = (
            task.template_path.read_text(encoding="utf-8")
            .replace("{user_input_text}", prompt)
            .replace("{variation_seed}", "")
        )

        user_content: list[dict[str, Any]] = [{"type": "text", "text": pe_prompt}]
        if image is not None:
            user_content.append({"type": "image_url", "image_url": {"url": to_image_url(image)}})

        result_text = self.client.chat_completion(
            messages=[{"role": "user", "content": user_content}],
            model=self.model,
            max_tokens=self.max_output_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": task.response_schema_name,
                    "schema": task.response_schema,
                    "strict": True,
                },
            },
        )

        try:
            pe_result = json.loads(result_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse {task.name} PE JSON: {exc}, response: {result_text}") from exc
        if not isinstance(pe_result, dict):
            raise ValueError(f"{task.name} PE response must be a JSON object")
        missing = [key for key in task.required_top_level_keys if key not in pe_result]
        if missing:
            raise ValueError(f"{task.name} PE response missing required fields {missing}: {result_text}")

        return render_markdown(pe_result)


_default_enhancer: PromptEnhancer | None = None


def enhance_prompt(prompt: str, image: str | Path | Image.Image | None = None) -> str:
    """Enhance a prompt (I2V when ``image`` is set, otherwise T2V).

    Returns ``prompt`` unchanged with a warning when ``MAGI2_PE_API_KEY`` is unset.
    """
    global _default_enhancer
    if _default_enhancer is None:
        api_key = os.environ.get(API_KEY_ENV)
        if not api_key:
            warnings.warn(
                f"{API_KEY_ENV} is not set: prompt enhancement is skipped and the prompt is used as given",
                stacklevel=2,
            )
            return prompt
        client = OpenAICompatibleClient(api_key, os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL)
        _default_enhancer = PromptEnhancer(client, model=os.environ.get(MODEL_ENV) or DEFAULT_MODEL)
    return _default_enhancer.enhance(prompt, image)


__all__ = [
    "API_KEY_ENV",
    "BASE_URL_ENV",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "I2V_TASK",
    "MAX_OUTPUT_TOKENS",
    "MODEL_ENV",
    "PROMPT_DIR",
    "T2V_TASK",
    "LLMClient",
    "OpenAICompatibleClient",
    "PromptEnhancer",
    "TaskSpec",
    "enhance_prompt",
    "to_image_url",
]

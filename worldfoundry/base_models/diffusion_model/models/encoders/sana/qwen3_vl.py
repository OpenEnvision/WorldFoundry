# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# Copyright 2026 WorldFoundry Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL multi-layer text conditioner for SANA-Video 2.5.

Adapted from NVlabs/Sana ``diffusion/model/qwen/qwen3_vl_text.py``
(commit ``f348d414272a80c3786f8236a7e7098d69dfe404``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ....components import ComponentBuildContext
from ....contracts import Conditioning, DiffusionRequest
from ....loaders import NativeCheckpointResolver
from ....optimizations import OffloadMode
from ...initializers.sana_video25 import resolve_sana_video25_geometry
from .av_prompt import SanaVideo25PromptRewriter, format_av_prompt

SANA_VIDEO25_QWEN3_VL_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
SANA_VIDEO25_QWEN3_VL_LAYERS: tuple[int, ...] = (6, 12, 18, 24, 30, 36)


class SanaVideo25Qwen3VLConditioner:
    """Text-only Qwen3-VL encoder concatenating six decoder layer hidden states."""

    template: str = SANA_VIDEO25_QWEN3_VL_TEMPLATE

    def __init__(
        self,
        language_model: nn.Module,
        tokenizer: Any,
        *,
        layers: Sequence[int] = SANA_VIDEO25_QWEN3_VL_LAYERS,
        max_length: int = 1024,
        encode_negative: bool = True,
        default_prompt_mode: str = "fast",
        default_rewriter: str = "small",
        offload_after_call: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        rewriter_fn: Callable[[Sequence[str], float], Sequence[str]] | None = None,
    ) -> None:
        self.model = language_model
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.layers = tuple(int(layer) for layer in layers)
        self.max_length = int(max_length)
        if self.max_length <= 0:
            raise ValueError("SANA-Video 2.5 max_length must be positive")
        self.encode_negative = bool(encode_negative)
        self.default_prompt_mode = str(default_prompt_mode).strip().lower()
        self.default_rewriter = str(default_rewriter)
        self.offload_after_call = bool(offload_after_call)
        self.compute_dtype = compute_dtype
        self.rewriter_fn = rewriter_fn
        self.prefix_length = len(self.tokenizer(self.template.split("{}")[0], add_special_tokens=False).input_ids)

    def num_tokens(self, prompt: str) -> int:
        """Return the number of non-prefix prompt tokens under the Qwen3-VL chat template."""

        return (
            len(self.tokenizer(self.template.format(prompt), add_special_tokens=False).input_ids) - self.prefix_length
        )

    @torch.no_grad()
    def encode_texts(
        self,
        prompts: Sequence[str],
        *,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Encode prompts into ``(B, max_length, hidden * len(layers))`` and boolean masks."""

        prompt_list = list(prompts)
        tokens = self.tokenizer(
            [self.template.format(prompt) for prompt in prompt_list],
            max_length=self.max_length + self.prefix_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)
        outputs = self.model(
            input_ids=tokens.input_ids,
            attention_mask=tokens.attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states
        hidden = torch.cat([hidden_states[layer] for layer in self.layers], dim=-1)
        features = hidden.new_zeros(len(prompt_list), self.max_length, hidden.shape[-1])
        mask = torch.zeros(len(prompt_list), self.max_length, dtype=torch.bool, device=hidden.device)
        for index in range(len(prompt_list)):
            valid = hidden[index, tokens.attention_mask[index].bool()][self.prefix_length :]
            features[index, : len(valid)] = valid
            mask[index, : len(valid)] = True
        return features, mask

    def _prepare_positive_prompts(self, request: DiffusionRequest, *, device: torch.device) -> tuple[str, ...]:
        prompt_mode = str(request.inputs.get("prompt_mode", self.default_prompt_mode)).strip().lower()
        if prompt_mode == "raw":
            return request.prompts
        if prompt_mode == "fast":
            return tuple(format_av_prompt(prompt) for prompt in request.prompts)
        if prompt_mode == "rewrite":
            geometry = resolve_sana_video25_geometry(request)
            if self.rewriter_fn is not None:
                return tuple(self.rewriter_fn(request.prompts, geometry.duration_seconds))
            rewriter_id = str(request.inputs.get("rewriter", self.default_rewriter))
            rewriter = SanaVideo25PromptRewriter(
                rewriter_id,
                device=device,
                dtype=self.compute_dtype,
            )
            try:
                return tuple(rewriter(request.prompts, duration=geometry.duration_seconds))
            finally:
                del rewriter
                if device.type == "cuda" and torch.cuda.is_available():
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
        raise ValueError(
            f"unsupported SANA-Video 2.5 prompt_mode {prompt_mode!r}; expected 'fast', 'rewrite', or 'raw'"
        )

    @torch.no_grad()
    def encode(
        self,
        request: DiffusionRequest,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Conditioning:
        del dtype
        positive_prompts = self._prepare_positive_prompts(request, device=device)
        if self.offload_after_call:
            self.model.to(device=device)
        try:
            text, text_mask = self.encode_texts(positive_prompts, device=device)
            positive: dict[str, object] = {"text": text, "text_mask": text_mask}
            negative: dict[str, object] = {}
            if self.encode_negative:
                negative_prompts = request.negative_prompts or ("",) * request.batch_size
                if len(set(negative_prompts)) == 1:
                    null_text, null_mask = self.encode_texts((negative_prompts[0],), device=device)
                    if request.batch_size > 1:
                        null_text = null_text.expand(request.batch_size, -1, -1)
                        null_mask = null_mask.expand(request.batch_size, -1)
                else:
                    null_text, null_mask = self.encode_texts(negative_prompts, device=device)
                negative = {"text": null_text, "text_mask": null_mask}
        finally:
            if self.offload_after_call:
                self.model.to(device="cpu")
                if device.type == "cuda" and torch.cuda.is_available():
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
        return Conditioning(positive=positive, negative=negative, shared={})


def _resolve_qwen3_vl_directory(root: Path) -> Path:
    nested = root / "text_encoder"
    if (nested / "config.json").is_file() and (nested / "tokenizer_config.json").is_file():
        return nested
    if (root / "config.json").is_file() and (root / "tokenizer_config.json").is_file():
        return root
    if (nested / "config.json").is_file():
        return nested
    if (root / "config.json").is_file():
        return root
    raise FileNotFoundError(f"SANA-Video 2.5 Qwen3-VL text_encoder config.json not found under {root}")


def build_sana_video25_conditioner(context: ComponentBuildContext) -> SanaVideo25Qwen3VLConditioner:
    """Build the Qwen3-VL-4B-Instruct multi-layer text conditioner without network fallback."""

    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    materialized = NativeCheckpointResolver().materialize(context.require_checkpoint("weights"))
    model_dir = _resolve_qwen3_vl_directory(materialized.root)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    full_model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=context.policy.dtype,
    )
    language_model = full_model.model.language_model.eval().requires_grad_(False)
    del full_model

    options = context.component_options
    staged_offload = bool(
        context.policy.device.type != "cpu"
        and options.get("offload", context.policy.offload.mode is not OffloadMode.NONE)
    )
    if not staged_offload:
        # Preserve FP32 rotary frequency buffers set by from_pretrained(torch_dtype=...).
        language_model = language_model.to(device=context.policy.device)

    raw_layers = options.get("layers", SANA_VIDEO25_QWEN3_VL_LAYERS)
    layers = tuple(int(layer) for layer in raw_layers)  # type: ignore[union-attr]
    return SanaVideo25Qwen3VLConditioner(
        language_model,
        tokenizer,
        layers=layers,
        max_length=int(options.get("max_length", 1024)),
        encode_negative=bool(options.get("encode_negative", True)),
        default_prompt_mode=str(options.get("prompt_mode", "fast")),
        default_rewriter=str(options.get("rewriter", "small")),
        offload_after_call=staged_offload,
        compute_dtype=context.policy.dtype,
    )


__all__ = [
    "SANA_VIDEO25_QWEN3_VL_LAYERS",
    "SANA_VIDEO25_QWEN3_VL_TEMPLATE",
    "SanaVideo25Qwen3VLConditioner",
    "build_sana_video25_conditioner",
]

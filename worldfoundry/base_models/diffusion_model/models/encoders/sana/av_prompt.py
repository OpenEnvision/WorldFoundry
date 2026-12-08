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

"""Structured audio-video prompt formatting and optional Qwen3 prompt rewriter.

Adapted from NVlabs/Sana ``diffusion/utils/av_prompt.py``
(commit ``f348d414272a80c3786f8236a7e7098d69dfe404``).

SANA-Video 2.5 expects prompts with three labeled sections in order::

    integrated_multimodal_description: <shots, subjects, actions, camera, speech, on-screen sounds>

    overall_soundscape: <ambient and physical sounds>

    non_diegetic_music: <background score>
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import torch

AV_PROMPT_FIELDS: tuple[str, ...] = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
AV_PROMPT_REWRITERS: Mapping[str, str] = {
    "small": "Qwen/Qwen3-4B-Instruct-2507",
    "large": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}
_FIELD_RE = re.compile(r"(?:^|(?<=\s))(" + "|".join(AV_PROMPT_FIELDS) + r")\s*:\s*")

REWRITE_SYSTEM_PROMPT = """You turn a user's idea into a prompt for a text-to-audio-video generator. Reply with exactly three labeled sections and nothing else:

integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...

integrated_multimodal_description
- Write one paragraph in English that follows the timeline of the clip. Begin with "[Shot 1]", then the visual style (for example "Live-action, cinematic," or "3D CG animation,") and the shot size and framing.
- Describe the subjects concretely (age, build, hair, clothing, colors), the setting, the lighting, every action in the order it happens, and how the camera moves (static, slow push in, pan left, tracking shot, handheld, and so on).
- Use a single shot unless the idea needs several. Each later shot starts with "[Shot N] At MM:SS.mmm, the camera cuts to", using increasing times inside the clip duration.
- Give every character who speaks or sings a stable ID such as (S1) or (S2) at first mention, with a short description of the voice. Put the spoken words inside <d>[Language] ...</d>, for example: The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>
- Add speech or singing only when the user asks for it. Keep the user's spoken words, lyrics and on-screen text verbatim and in their original language; put on-screen text in double quotes.
- Mention sounds made by visible events, such as a door slamming or a guitar being played on screen.

overall_soundscape
- One to four English sentences about ambient sound, physical action sounds and non-verbal human sounds (wind, traffic, footsteps, breathing, laughter). Do not repeat dialogue. Write N/A only if the user asks for complete silence.

non_diegetic_music
- One to three English sentences describing background score that the characters cannot hear: instruments, tempo, rhythm and changes in loudness. Write N/A if there should be no score.

Keep the user's intent, add vivid but plausible details, and make the action fit the requested duration."""

_EXAMPLE_USER = "Duration: 5 seconds. Idea: a street musician plays violin in the rain"
_EXAMPLE_ASSISTANT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot at night frames a young "
    "street musician with short curly black hair and a soaked grey wool coat, standing under a flickering neon sign "
    "on a narrow cobblestone street. Rain streaks through the warm pink light as she rests a dark wooden violin "
    "under her chin and draws the bow in long, slow strokes, the instrument producing a clear, mournful melody. The "
    "camera slowly pushes in toward her face while droplets bounce off the violin's varnished body and a passer-by "
    "with a black umbrella pauses behind her.\n"
    "overall_soundscape: Steady rain patters on the cobblestones and drips from a metal awning, with the soft hiss of "
    "a car passing through puddles in the distance.\n"
    "non_diegetic_music: N/A"
)


def parse_av_prompt(text: str) -> dict[str, str] | None:
    """Return the sections of a structured prompt, or ``None`` for plain text."""

    matches = list(_FIELD_RE.finditer(text))
    if not matches or matches[0].group(1) != AV_PROMPT_FIELDS[0]:
        return None
    fields: dict[str, str] = {}
    for match, following in zip(matches, [*matches[1:], None], strict=True):
        fields.setdefault(
            match.group(1),
            text[match.end() : following.start() if following else None].strip(),
        )
    return fields


def format_av_prompt(prompt: str | Mapping[str, str]) -> str:
    """Serialize a prompt into the SANA-Video 2.5 structured format."""

    if isinstance(prompt, Mapping):
        fields: Mapping[str, str] = prompt
    else:
        fields = parse_av_prompt(prompt) or {AV_PROMPT_FIELDS[0]: prompt.strip()}
    return "\n\n".join(f"{key}: {fields[key].strip()}" for key in AV_PROMPT_FIELDS if fields.get(key))


class SanaVideo25PromptRewriter:
    """Optional Qwen3 LLM rewriter that expands short ideas into structured AV prompts."""

    def __init__(
        self,
        model_path: str = "small",
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved = AV_PROMPT_REWRITERS.get(str(model_path), str(model_path))
        self.model_path = resolved
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=local_files_only)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                resolved,
                torch_dtype=dtype,
                local_files_only=local_files_only,
            )
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def __call__(
        self,
        prompts: Sequence[str],
        *,
        duration: float,
        max_new_tokens: int = 1024,
    ) -> list[str]:
        results: list[str] = []
        for prompt in prompts:
            if parse_av_prompt(prompt) is not None:
                results.append(format_av_prompt(prompt))
                continue
            messages = [
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": _EXAMPLE_USER},
                {"role": "assistant", "content": _EXAMPLE_ASSISTANT},
                {"role": "user", "content": f"Duration: {duration:g} seconds. Idea: {prompt.strip()}"},
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            answer = self.tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            fields = parse_av_prompt(answer.strip())
            results.append(format_av_prompt(fields if fields and fields.get(AV_PROMPT_FIELDS[0]) else prompt))
        return results


__all__ = [
    "AV_PROMPT_FIELDS",
    "AV_PROMPT_REWRITERS",
    "REWRITE_SYSTEM_PROMPT",
    "SanaVideo25PromptRewriter",
    "format_av_prompt",
    "parse_av_prompt",
]

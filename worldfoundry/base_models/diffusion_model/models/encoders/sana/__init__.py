"""Sana Gemma-2 :class:`~...contracts.ConditionEncoder` role.

Package entry for Sana image prompt conditioning.
:class:`~.component.SanaPromptConditioner` tokenizes prompts
with Gemma-2 and returns ``Conditioning`` maps for the Sana
DiT.

Text-only; image latents are
:mod:`~...autoencoders.sana`.  Does not rewrite user prompt
strings.

Sibling of LTX Gemma-3 (:mod:`~..ltx`) but a different
connector and hidden-size contract.
"""

from .av_prompt import (
    AV_PROMPT_FIELDS,
    AV_PROMPT_REWRITERS,
    REWRITE_SYSTEM_PROMPT,
    SanaVideo25PromptRewriter,
    format_av_prompt,
    parse_av_prompt,
)
from .component import SanaPromptConditioner, build_sana_prompt_conditioner
from .qwen3_vl import (
    SANA_VIDEO25_QWEN3_VL_LAYERS,
    SANA_VIDEO25_QWEN3_VL_TEMPLATE,
    SanaVideo25Qwen3VLConditioner,
    build_sana_video25_conditioner,
)
from .refiner import SanaWMRefinerConditioner, build_sana_wm_refiner_conditioner

__all__ = [
    "AV_PROMPT_FIELDS",
    "AV_PROMPT_REWRITERS",
    "REWRITE_SYSTEM_PROMPT",
    "SANA_VIDEO25_QWEN3_VL_LAYERS",
    "SANA_VIDEO25_QWEN3_VL_TEMPLATE",
    "SanaPromptConditioner",
    "SanaVideo25PromptRewriter",
    "SanaVideo25Qwen3VLConditioner",
    "SanaWMRefinerConditioner",
    "build_sana_prompt_conditioner",
    "build_sana_video25_conditioner",
    "build_sana_wm_refiner_conditioner",
    "format_av_prompt",
    "parse_av_prompt",
]

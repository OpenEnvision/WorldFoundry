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

"""Public SANA-Video 2.5 product pipelines over the native joint-multimodal runner."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from ..native_diffusion import NativeVisualDiffusionPipeline


class SanaVideo25Pipeline(NativeVisualDiffusionPipeline):
    """Text-to-768p video with synchronized 32 kHz stereo audio (30-step base)."""

    MODEL_ID: ClassVar[str] = "sana-video-2.5"
    OWNER: ClassVar[str] = "SANA-Video 2.5"
    CHECKPOINT_ROLES: ClassVar[tuple[str, ...]] = (
        "dit",
        "text-encoder",
        "video-vae",
        "audio-vae",
    )
    PRIMARY_CHECKPOINT_ROLE: ClassVar[str | None] = "dit"
    GENERATION_TYPE: str = "t2v"
    DEFAULT_HEIGHT: int = 768
    DEFAULT_WIDTH: int = 1344
    DEFAULT_NUM_FRAMES: int = 121
    DEFAULT_NUM_INFERENCE_STEPS: int = 30
    DEFAULT_GUIDANCE_SCALE: float = 6.0
    DEFAULT_NEGATIVE_PROMPT: str | None = ""
    DEFAULT_FPS: int = 24
    NUM_INFERENCE_STEP_ALIASES: ClassVar[tuple[str, ...]] = ("step", "steps", "infer_steps")
    DEFAULT_SCHEDULER_OPTIONS: Mapping[str, object] = {
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "video_cfg_high_noise": 3.0,
        "cfg_threshold": 0.85,
        "audio_cfg": 7.0,
        "video_cfg_interval": (0.5, 1.0),
        "audio_cfg_interval": (0.3, 1.0),
        "video_cfg_rescale": 0.7,
        "eta": 0.6,
    }
    REQUEST_INPUT_DEFAULTS: Mapping[str, object] = {
        "duration": None,
        "prompt_mode": "fast",
        "rewriter": "small",
        "trim_closing_frame": True,
    }

    @classmethod
    def _checkpoint_overrides(
        cls,
        model_path: str | Mapping[str, Any] | None,
        options: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        explicit = options.get("checkpoint_overrides")
        if isinstance(explicit, Mapping):
            return {str(name): value for name, value in explicit.items()}

        overrides: dict[str, Any] = {}
        source = options.get(
            "dit_path",
            options.get(
                "checkpoint_path",
                options.get(
                    "checkpoint_dir",
                    options.get("pretrained_model_path", options.get("model_path", model_path)),
                ),
            ),
        )
        if not isinstance(source, (str, Path)):
            checkpoint_root = os.getenv("WORLDFOUNDRY_CKPT_DIR") or os.getenv("WORLDEVALS_CKPT_DIR")
            if checkpoint_root:
                candidate = Path(checkpoint_root).expanduser() / "Efficient-Large-Model--SANA-Video_2.5"
                if candidate.is_dir():
                    source = candidate

        sana_root: Path | None = None
        if isinstance(source, (str, Path)):
            value = str(source)
            if "://" in value:
                overrides["dit"] = value
            else:
                resolved = Path(value).expanduser()
                overrides["dit"] = str(resolved)
                if resolved.is_dir():
                    sana_root = resolved

        text_encoder_source = options.get("text_encoder_path")
        if isinstance(text_encoder_source, (str, Path)):
            overrides["text-encoder"] = str(Path(text_encoder_source).expanduser())
        elif sana_root is not None and (sana_root / "text_encoder").is_dir():
            overrides["text-encoder"] = str(sana_root)

        video_vae_source = options.get("video_vae_path", options.get("vae_path"))
        if isinstance(video_vae_source, (str, Path)):
            overrides["video-vae"] = str(Path(video_vae_source).expanduser())
        elif sana_root is not None:
            sibling = sana_root.parent / "Efficient-Large-Model--LTX-2.3-Diffusers"
            if sibling.is_dir():
                overrides["video-vae"] = str(sibling)

        audio_vae_source = options.get("audio_vae_path")
        if isinstance(audio_vae_source, (str, Path)):
            overrides["audio-vae"] = str(Path(audio_vae_source).expanduser())
        elif sana_root is not None:
            sibling = sana_root.parent / "MiniMaxAI--MiniMax-H3"
            if sibling.is_dir():
                overrides["audio-vae"] = str(sibling)

        return overrides or None

    @classmethod
    def _component_options(
        cls,
        options: Mapping[str, Any],
    ) -> dict[str, dict[str, object]] | None:
        resolved = super()._component_options(options)
        merged: dict[str, dict[str, object]] = {k: dict(v) for k, v in (resolved or {}).items()}

        lora_path = options.get("lora_path")
        if lora_path is not None:
            if not isinstance(lora_path, (str, Path)) or not str(lora_path).strip():
                raise ValueError("lora_path must be a non-empty filesystem path")
            denoiser_opts = dict(merged.get("denoiser:main", {}))
            denoiser_opts["lora_path"] = str(Path(lora_path).expanduser())
            merged["denoiser:main"] = denoiser_opts

        for key in ("prompt_mode", "rewriter"):
            if options.get(key) is not None:
                cond_opts = dict(merged.get("conditioner:main", {}))
                cond_opts[key] = options[key]
                merged["conditioner:main"] = cond_opts

        for key in ("tiled", "trim_closing_frame"):
            if options.get(key) is not None:
                dec_opts = dict(merged.get("decoder:main", {}))
                dec_opts[key] = bool(options[key])
                merged["decoder:main"] = dec_opts

        return merged or None


class SanaVideo25FewStepPipeline(SanaVideo25Pipeline):
    """Distilled 8-step / 4-step guidance-free SANA-Video 2.5 pipeline."""

    MODEL_ID: ClassVar[str] = "sana-video-2.5-fewstep"
    DEFAULT_NUM_INFERENCE_STEPS: int = 8
    DEFAULT_GUIDANCE_SCALE: float = 1.0
    DEFAULT_SCHEDULER_OPTIONS: Mapping[str, object] = {
        "audio_shift": 2.0,
    }


__all__ = [
    "SanaVideo25FewStepPipeline",
    "SanaVideo25Pipeline",
]

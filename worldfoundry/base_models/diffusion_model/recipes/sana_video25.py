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

"""Native declarative recipes for SANA-Video 2.5 (base and few-step)."""

from __future__ import annotations

from ..components import STANDARD_COMPONENT_BINDINGS, ComponentKey, ComponentKind, ComponentSpec, ExecutionSpec
from ..loaders import CheckpointSpec
from ..models.autoencoders.sana import build_sana_video25_media_decoder
from ..models.denoisers.sana_video25 import build_sana_video25_denoiser
from ..models.encoders.sana import build_sana_video25_conditioner
from ..models.initializers.sana_video25 import build_sana_video25_initializer
from ..schedulers import build_sana_video25_fewstep_scheduler, build_sana_video25_scheduler
from .spec import NativeDiffusionRecipe

SANA_VIDEO25_REPO_ID = "Efficient-Large-Model/SANA-Video_2.5"
SANA_VIDEO25_REVISION = "49542809a6056358ec4ebf3fe4973669103d1752"

SANA_VIDEO25_VIDEO_VAE_REPO_ID = "Efficient-Large-Model/LTX-2.3-Diffusers"
SANA_VIDEO25_VIDEO_VAE_REVISION = "362acdf779d42e785fb26910c32254e9458e78c2"

SANA_VIDEO25_AUDIO_VAE_REPO_ID = "MiniMaxAI/MiniMax-H3"
SANA_VIDEO25_AUDIO_VAE_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"

SANA_VIDEO25_BASE_ALIASES: tuple[str, ...] = (
    "sana-video2.5",
    "sana-video25",
    "sana-video-2.5-base",
    "Efficient-Large-Model/SANA-Video_2.5",
)
SANA_VIDEO25_FEWSTEP_ALIASES: tuple[str, ...] = (
    "sana-video2.5-fewstep",
    "sana-video25-fewstep",
)

SANA_VIDEO25_TEXT_ENCODER_WEIGHT_FILES: tuple[str, ...] = (
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
)
SANA_VIDEO25_TEXT_ENCODER_RESOURCES: tuple[str, ...] = (
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/tokenizer.json",
    "text_encoder/tokenizer_config.json",
    "text_encoder/vocab.json",
    "text_encoder/merges.txt",
    "text_encoder/chat_template.json",
)


def _shared_checkpoints(*, fewstep: bool) -> dict[str, CheckpointSpec]:
    dit_file = "checkpoints/SANA_Video_2.5_fewstep.safetensors" if fewstep else "checkpoints/SANA_Video_2.5.safetensors"
    dit_license = "MiniMax-H3-Community" if fewstep else "Apache-2.0"
    return {
        "dit": CheckpointSpec(
            repo_id=SANA_VIDEO25_REPO_ID,
            revision=SANA_VIDEO25_REVISION,
            files=(dit_file,),
            metadata={"license": dit_license},
        ),
        "text-encoder": CheckpointSpec(
            repo_id=SANA_VIDEO25_REPO_ID,
            revision=SANA_VIDEO25_REVISION,
            files=SANA_VIDEO25_TEXT_ENCODER_WEIGHT_FILES,
            resources=SANA_VIDEO25_TEXT_ENCODER_RESOURCES,
            allow_patterns=("text_encoder/*",),
            metadata={"license": "Apache-2.0"},
        ),
        "video-vae": CheckpointSpec(
            repo_id=SANA_VIDEO25_VIDEO_VAE_REPO_ID,
            revision=SANA_VIDEO25_VIDEO_VAE_REVISION,
            files=("vae/diffusion_pytorch_model.safetensors",),
            resources=("vae/config.json",),
            allow_patterns=("vae/config.json", "vae/diffusion_pytorch_model.safetensors"),
        ),
        "audio-vae": CheckpointSpec(
            repo_id=SANA_VIDEO25_AUDIO_VAE_REPO_ID,
            revision=SANA_VIDEO25_AUDIO_VAE_REVISION,
            files=("audio_vae/diffusion_pytorch_model.safetensors",),
            resources=("audio_vae/config.json",),
            allow_patterns=("audio_vae/config.json", "audio_vae/diffusion_pytorch_model.safetensors"),
            metadata={"license": "MiniMax-H3-Community"},
        ),
    }


def _sana_video25_recipe(
    *,
    model_id: str,
    aliases: tuple[str, ...],
    fewstep: bool,
) -> NativeDiffusionRecipe:
    denoiser = ComponentKey(ComponentKind.DENOISER)
    conditioner = ComponentKey(ComponentKind.CONDITIONER)
    initializer = ComponentKey(ComponentKind.LATENT_INITIALIZER)
    scheduler = ComponentKey(ComponentKind.SCHEDULER)
    decoder = ComponentKey(ComponentKind.DECODER)

    scheduler_factory = build_sana_video25_fewstep_scheduler if fewstep else build_sana_video25_scheduler
    capabilities = frozenset(
        {
            "text-to-video",
            "text-to-audio-video",
            "synchronized-stereo-audio",
            "few-step-distilled" if fewstep else "classifier-free-guidance",
        }
    )
    return NativeDiffusionRecipe(
        model_id=model_id,
        aliases=aliases,
        components=(
            ComponentSpec(
                denoiser,
                build_sana_video25_denoiser,
                {"weights": "dit"},
                {"fewstep": fewstep},
            ),
            ComponentSpec(
                conditioner,
                build_sana_video25_conditioner,
                {"weights": "text-encoder"},
                {
                    "max_length": 1024,
                    "encode_negative": not fewstep,
                    "prompt_mode": "fast",
                },
            ),
            ComponentSpec(
                initializer,
                build_sana_video25_initializer,
            ),
            ComponentSpec(
                scheduler,
                scheduler_factory,
            ),
            ComponentSpec(
                decoder,
                build_sana_video25_media_decoder,
                {"video_vae": "video-vae", "audio_vae": "audio-vae"},
                {"tiled": False, "trim_closing_frame": True},
            ),
        ),
        execution=ExecutionSpec(
            strategy="joint-multimodal",
            bindings=dict(STANDARD_COMPONENT_BINDINGS),
            options={"step_noise_seed_offset": 7919},
        ),
        checkpoints=_shared_checkpoints(fewstep=fewstep),
        capabilities=capabilities,
        options={
            "family": "sana-video-2.5",
            "fewstep": fewstep,
            "default_height": 768,
            "default_width": 1344,
            "default_num_frames": 121,
            "default_fps": 24,
            "default_steps": 8 if fewstep else 30,
            "default_guidance_scale": 1.0 if fewstep else 6.0,
            "audio_sample_rate": 32000,
        },
    )


def sana_video25_recipe() -> NativeDiffusionRecipe:
    """Return the native 30-step base SANA-Video 2.5 recipe (768p + 32 kHz stereo audio)."""

    return _sana_video25_recipe(
        model_id="sana-video-2.5",
        aliases=SANA_VIDEO25_BASE_ALIASES,
        fewstep=False,
    )


def sana_video25_fewstep_recipe() -> NativeDiffusionRecipe:
    """Return the native 8/4-step distilled SANA-Video 2.5 recipe (guidance-free)."""

    return _sana_video25_recipe(
        model_id="sana-video-2.5-fewstep",
        aliases=SANA_VIDEO25_FEWSTEP_ALIASES,
        fewstep=True,
    )


__all__ = [
    "SANA_VIDEO25_AUDIO_VAE_REPO_ID",
    "SANA_VIDEO25_AUDIO_VAE_REVISION",
    "SANA_VIDEO25_BASE_ALIASES",
    "SANA_VIDEO25_FEWSTEP_ALIASES",
    "SANA_VIDEO25_REPO_ID",
    "SANA_VIDEO25_REVISION",
    "SANA_VIDEO25_TEXT_ENCODER_RESOURCES",
    "SANA_VIDEO25_TEXT_ENCODER_WEIGHT_FILES",
    "SANA_VIDEO25_VIDEO_VAE_REPO_ID",
    "SANA_VIDEO25_VIDEO_VAE_REVISION",
    "sana_video25_fewstep_recipe",
    "sana_video25_recipe",
]

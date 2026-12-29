# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (configs/magi2.json),
# released under the MAGI Model Community License Agreement v1.0.

"""Native declarative diffusion recipe for MAGI-2 (482B MoE joint audio-video)."""

from __future__ import annotations

from ..components import STANDARD_COMPONENT_BINDINGS, ComponentKey, ComponentKind, ComponentSpec, ExecutionSpec
from ..loaders import CheckpointSpec
from ..models.autoencoders.magi2.media_codec import build_magi2_media_decoder
from ..models.denoisers.magi2 import build_magi2_denoiser
from ..models.encoders.magi2.qwen35_joint import build_magi2_conditioner
from ..models.initializers.magi2 import build_magi2_initializer
from ..schedulers import build_magi2_euler_scheduler
from .spec import NativeDiffusionRecipe

MAGI2_REPO_ID = "sand-ai/MAGI-2"
MAGI2_TURBO_VAE_REPO_ID = "sand-ai/MAGI-2-TurboVAED"
MAGI2_TEXT_ENCODER_REPO_ID = "Qwen/Qwen3.5-27B"
MAGI2_VIDEO_VAE_REPO_ID = "Wan-AI/Wan2.2-TI2V-5B"
MAGI2_AUDIO_VAE_REPO_ID = "earlab/EAR_VAE"

MAGI2_ALIASES: tuple[str, ...] = (
    "magi-2",
    "sand-ai/MAGI-2",
)


def _magi2_checkpoints() -> dict[str, CheckpointSpec]:
    return {
        "dit": CheckpointSpec(
            repo_id=MAGI2_REPO_ID,
            files=("model.safetensors.index.json",),
            allow_patterns=("*.safetensors", "model.safetensors.index.json", "config.json"),
            metadata={"license": "MAGI-Model-Community-License-1.0"},
        ),
        "audio-latent-stats": CheckpointSpec(
            repo_id=MAGI2_REPO_ID,
            files=("audio_latent_stats.safetensors",),
            allow_patterns=("audio_latent_stats.safetensors",),
            metadata={"license": "MAGI-Model-Community-License-1.0"},
        ),
        "turbo-vae": CheckpointSpec(
            repo_id=MAGI2_TURBO_VAE_REPO_ID,
            files=("model.safetensors",),
            resources=("config.json",),
            allow_patterns=("config.json", "model.safetensors"),
            metadata={"license": "Apache-2.0"},
        ),
        "text-encoder": CheckpointSpec(
            repo_id=MAGI2_TEXT_ENCODER_REPO_ID,
            files=("model.safetensors.index.json",),
            resources=("config.json", "tokenizer_config.json"),
            allow_patterns=("*.safetensors", "*.json", "*.txt", "*.jinja", "*.tiktoken", "*.model"),
            metadata={"license": "Apache-2.0"},
        ),
        "video-vae": CheckpointSpec(
            repo_id=MAGI2_VIDEO_VAE_REPO_ID,
            files=("Wan2.2_VAE.pth",),
            allow_patterns=("Wan2.2_VAE.pth",),
            metadata={"license": "Apache-2.0"},
        ),
        "audio-vae": CheckpointSpec(
            repo_id=MAGI2_AUDIO_VAE_REPO_ID,
            files=("pretrained_weight/ear_vae_44k.pyt",),
            allow_patterns=("pretrained_weight/ear_vae_44k.pyt",),
            metadata={"license": "Apache-2.0"},
        ),
    }


def magi2_recipe() -> NativeDiffusionRecipe:
    """Return the native 16-step guidance-free MAGI-2 T2V / I2V / R2V recipe."""
    denoiser = ComponentKey(ComponentKind.DENOISER)
    conditioner = ComponentKey(ComponentKind.CONDITIONER)
    initializer = ComponentKey(ComponentKind.LATENT_INITIALIZER)
    scheduler = ComponentKey(ComponentKind.SCHEDULER)
    decoder = ComponentKey(ComponentKind.DECODER)

    return NativeDiffusionRecipe(
        model_id="magi2",
        aliases=MAGI2_ALIASES,
        components=(
            ComponentSpec(
                denoiser,
                build_magi2_denoiser,
                {"weights": "dit"},
                {"vae_stride": (4, 16, 16)},
            ),
            ComponentSpec(
                conditioner,
                build_magi2_conditioner,
                {
                    "weights": "text-encoder",
                    "video_vae": "video-vae",
                    "audio_vae": "audio-vae",
                    "audio_latent_stats": "audio-latent-stats",
                },
                {
                    "offload": True,
                    "enhance_prompt": False,
                },
            ),
            ComponentSpec(
                initializer,
                build_magi2_initializer,
                options={
                    "video_channels": 48,
                    "audio_channels": 64,
                    "vae_stride": (4, 16, 16),
                },
            ),
            ComponentSpec(
                scheduler,
                build_magi2_euler_scheduler,
                options={
                    "shift": 7.0,
                    "audio_shift": 3.0,
                },
            ),
            ComponentSpec(
                decoder,
                build_magi2_media_decoder,
                {
                    "turbo_vae": "turbo-vae",
                    "video_vae": "video-vae",
                    "audio_vae": "audio-vae",
                    "audio_latent_stats": "audio-latent-stats",
                },
                {
                    "video_decoder": "turbo",
                },
            ),
        ),
        execution=ExecutionSpec(
            strategy="joint-multimodal",
            bindings=dict(STANDARD_COMPONENT_BINDINGS),
        ),
        checkpoints=_magi2_checkpoints(),
        capabilities=frozenset(
            {
                "text-to-video",
                "image-to-video",
                "reference-to-video",
                "text-to-audio-video",
                "synchronized-stereo-audio",
            }
        ),
        options={
            "family": "magi2",
            "default_resolution": "720p",
            "default_aspect_ratio": "16:9",
            "default_height": 720,
            "default_width": 1280,
            "default_seconds": 10.0,
            "default_fps": 25.0,
            "default_steps": 16,
            "default_guidance_scale": 1.0,
            "default_seed": 42,
            "audio_sample_rate": 44100,
        },
    )


__all__ = [
    "MAGI2_ALIASES",
    "MAGI2_AUDIO_VAE_REPO_ID",
    "MAGI2_REPO_ID",
    "MAGI2_TEXT_ENCODER_REPO_ID",
    "MAGI2_TURBO_VAE_REPO_ID",
    "MAGI2_VIDEO_VAE_REPO_ID",
    "magi2_recipe",
]

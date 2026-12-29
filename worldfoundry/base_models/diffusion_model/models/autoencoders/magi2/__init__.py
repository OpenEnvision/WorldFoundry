# Ported from SandAI MAGI-2-preview (Apache-2.0) and MAGI-2 (MAGI Model Community License v1.0).
"""MAGI-2 video and audio VAE components (lazy package exports).

Exposes:
    - Wan2_2_VAE / Magi2VideoVAE   : Wan2.2 causal-3D video encode/decode VAE (z_dim=48).
    - TurboVAED / Magi2TurboDecoder: decode-only student (sliding-window decode).
    - AudioAutoencoder / Magi2AudioVAE: Stable-Audio-Open Oobleck stereo VAE (MAGI-2-preview).
    - EAR_VAE / Magi2EarAudioVAE   : 44.1 kHz εar-VAE stereo audio codec (MAGI-2).
    - Magi2MediaDecoder / build_magi2_media_decoder: joint video-audio decoder (MAGI-2).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # video encode/decode VAE
    "Wan2_2_VAE": (".video_vae", "Wan2_2_VAE"),
    "Magi2VideoVAE": (".video_vae", "Wan2_2_VAE"),
    "get_vae2_2": (".video_vae", "get_vae2_2"),
    # turbo decode-only student
    "TurboVAED": (".turbo_decoder", "TurboVAED"),
    "Magi2TurboDecoder": (".turbo_decoder", "TurboVAED"),
    "get_turbo_vaed": (".turbo_decoder", "get_turbo_vaed"),
    "load_turbo_vaed_safetensors": (".turbo_decoder", "load_turbo_vaed_safetensors"),
    # preview audio VAE (Stable-Audio-Open)
    "AudioAutoencoder": (".audio_vae", "AudioAutoencoder"),
    "Magi2AudioVAE": (".audio_vae", "AudioAutoencoder"),
    "create_model_from_config": (".audio_vae", "create_model_from_config"),
    # MAGI-2 audio VAE (εar-VAE) and joint media decoder
    "EAR_VAE": (".ear_vae", "EAR_VAE"),
    "Magi2EarAudioVAE": (".ear_vae", "Magi2EarAudioVAE"),
    "Magi2MediaDecoder": (".media_codec", "Magi2MediaDecoder"),
    "build_magi2_media_decoder": (".media_codec", "build_magi2_media_decoder"),
    "encode_first_frame": (".media_codec", "encode_first_frame"),
    "encode_video_frames": (".media_codec", "encode_video_frames"),
    "frames_to_vae_input": (".media_codec", "frames_to_vae_input"),
    # configs / stats
    "VideoVAEConfig": (".config", "VideoVAEConfig"),
    "TurboDecoderConfig": (".config", "TurboDecoderConfig"),
    "AudioVAEConfig": (".config", "AudioVAEConfig"),
    "WAN22_LATENTS_MEAN": (".config", "WAN22_LATENTS_MEAN"),
    "WAN22_LATENTS_STD": (".config", "WAN22_LATENTS_STD"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})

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

"""Synchronized audio-video media decoder for SANA-Video 2.5.

Reuses WorldFoundry's canonical :class:`DiffusersLTX2TensorVideoCodec` (LTX-2.3
video VAE) and :class:`MiniMaxH3AudioVAE` (32 kHz mono DAC+BigVGAN audio VAE),
packing left and right stereo channels into 64-channel latent tokens.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from ....components import ComponentBuildContext
from ....contracts import DiffusionRequest, ModalityState
from ....loaders import CheckpointSpec, NativeCheckpointResolver
from ....optimizations import OffloadMode
from ....runners.multistage import MultiModalLatentDecoder
from ...initializers.sana_video25 import resolve_sana_video25_geometry
from ..ltx.component import DiffusersLTX2TensorVideoCodec, load_diffusers_ltx2_tensor_video_codec
from ..minimax_h3_audio import MiniMaxH3AudioVAE, MiniMaxH3AudioVAEArchConfig, MiniMaxH3AudioVAEConfig
from ..minimax_h3_loading import load_minimax_h3_vae_weights


class StereoAudioVAECodec(nn.Module):
    """Stereo wrapper around the canonical 32 kHz mono MiniMax-H3 audio VAE.

    Packs left and right channels into one 64-channel token per time step
    (``[left_0..31, right_0..31]``) with FP32 per-channel latent statistics.
    """

    sample_rate: int = 32000
    hop_length: int = 800
    latent_channels: int = 32

    def __init__(
        self,
        vae: nn.Module,
        *,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
        sample_rate: int = 32000,
        hop_length: int = 800,
        latent_channels: int = 32,
        compute_device: str | torch.device | None = None,
        offload_after_call: bool = False,
    ) -> None:
        super().__init__()
        self.vae = vae.float().eval().requires_grad_(False)
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.latent_channels = int(latent_channels)
        mean_values = [0.0] * self.latent_channels if latents_mean is None else [float(v) for v in latents_mean]
        std_values = [1.0] * self.latent_channels if latents_std is None else [float(v) for v in latents_std]
        if len(mean_values) != self.latent_channels or len(std_values) != self.latent_channels:
            raise ValueError(
                f"latents_mean/latents_std length must match latent_channels={self.latent_channels}, "
                f"got {len(mean_values)} and {len(std_values)}"
            )
        self.register_buffer("mean", torch.tensor(mean_values, dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.tensor(std_values, dtype=torch.float32)[None, :, None])
        first_param = next(self.vae.parameters(), None)
        fallback_device = first_param.device if first_param is not None else torch.device("cpu")
        self.compute_device = torch.device(compute_device or fallback_device)
        self.offload_after_call = bool(offload_after_call)

    def _activate(self) -> None:
        self.to(device=self.compute_device)

    def _deactivate(self) -> None:
        if not self.offload_after_call:
            return
        self.to(device="cpu")
        if self.compute_device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.compute_device):
                torch.cuda.empty_cache()

    @torch.no_grad()
    def encode(self, waveform: Tensor) -> Tensor:
        """Encode stereo waveform ``(B, 2, S)`` at 32 kHz into ``(B, ceil(S / hop), 64)``."""

        batch, channels, samples = waveform.shape
        if channels != 2:
            raise ValueError(
                f"StereoAudioVAECodec expects 2-channel stereo waveform, got shape {tuple(waveform.shape)}"
            )
        self._activate()
        try:
            mono = waveform.to(device=self.compute_device, dtype=torch.float32).reshape(batch * 2, 1, samples)
            with torch.autocast(device_type=self.compute_device.type, enabled=False):
                encoded = self.vae.encode(mono)
                z = encoded.latent_dist.mode() if hasattr(encoded, "latent_dist") else encoded
                z = (z.float() - self.mean) / self.std
            steps = math.ceil(samples / self.hop_length)
            return z.reshape(batch, 2, self.latent_channels, steps).permute(0, 3, 1, 2).flatten(-2)
        finally:
            self._deactivate()

    @torch.no_grad()
    def decode(self, latents: Tensor, num_samples: int | None = None) -> Tensor:
        """Decode packed stereo latents ``(B, T, 64)`` into ``(B, 2, S)`` float32 waveform."""

        batch, steps, channels = latents.shape
        if channels != 2 * self.latent_channels:
            raise ValueError(f"StereoAudioVAECodec expects {2 * self.latent_channels} latent channels, got {channels}")
        self._activate()
        try:
            z = (
                latents.to(device=self.compute_device, dtype=torch.float32)
                .reshape(batch, steps, 2, self.latent_channels)
                .permute(0, 2, 3, 1)
                .reshape(batch * 2, self.latent_channels, steps)
            )
            with torch.autocast(device_type=self.compute_device.type, enabled=False):
                decoded = self.vae.decode(z * self.std + self.mean)
                sample = decoded.sample if hasattr(decoded, "sample") else decoded
                waveform = sample.reshape(batch, 2, -1)
            return waveform[..., :num_samples].float()
        finally:
            self._deactivate()


def _resolve_audio_vae_directory(root: Path) -> Path:
    nested = root / "audio_vae"
    if (nested / "config.json").is_file():
        return nested
    if (root / "config.json").is_file():
        return root
    raise FileNotFoundError(f"MiniMax-H3 audio VAE config.json not found under {root}")


def load_stereo_audio_vae_codec(
    checkpoint: CheckpointSpec,
    *,
    compute_device: torch.device,
    offload: bool = False,
) -> StereoAudioVAECodec:
    """Load the canonical MiniMax-H3 audio VAE checkpoint into :class:`StereoAudioVAECodec`."""

    materialized = NativeCheckpointResolver().materialize(checkpoint)
    component_root = _resolve_audio_vae_directory(materialized.root)
    raw_config = json.loads((component_root / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise TypeError(f"audio VAE config.json must contain a JSON object: {component_root / 'config.json'}")

    sample_rate = int(raw_config.get("sampling_rate", raw_config.get("sample_rate", 32000)))
    latent_channels = int(raw_config.get("latent_channels", raw_config.get("vae_latent_channels", 32)))
    latents_mean = raw_config.get("latents_mean")
    latents_std = raw_config.get("latents_std")

    vae_config = MiniMaxH3AudioVAEConfig(
        arch_config=MiniMaxH3AudioVAEArchConfig(
            sample_rate=sample_rate,
            latent_channels=latent_channels,
            latents_mean=list(latents_mean) if latents_mean is not None else None,
            latents_std=list(latents_std) if latents_std is not None else None,
        )
    )
    vae = MiniMaxH3AudioVAE(vae_config)
    load_minimax_h3_vae_weights(vae, component_root, strict=True)
    codec = StereoAudioVAECodec(
        vae,
        latents_mean=latents_mean,
        latents_std=latents_std,
        sample_rate=sample_rate,
        hop_length=int(getattr(vae, "hop_length", 800)),
        latent_channels=latent_channels,
        compute_device=compute_device,
        offload_after_call=bool(compute_device.type != "cpu" and offload),
    )
    if not codec.offload_after_call:
        codec.to(device=compute_device)
    return codec


class SanaVideo25MediaDecoder(MultiModalLatentDecoder):
    """Decode coupled video and stereo-audio latents into aligned media tensors."""

    def __init__(
        self,
        video_codec: DiffusersLTX2TensorVideoCodec,
        audio_codec: StereoAudioVAECodec,
        *,
        trim_closing_frame: bool = True,
    ) -> None:
        self.video_codec = video_codec
        self.audio_codec = audio_codec
        self.trim_closing_frame = bool(trim_closing_frame)

    def decode(self, latents: Tensor, request: DiffusionRequest) -> Tensor:
        """Satisfy :class:`~...contracts.LatentDecoder` for single-tensor video decoding."""

        video = self.video_codec.decode(latents, request)
        if not bool(request.inputs.get("return_latent", False)):
            trim = bool(request.inputs.get("trim_closing_frame", self.trim_closing_frame))
            if trim and video.ndim == 5 and video.shape[2] > 1:
                video = video[:, :, :-1]
        return video

    def decode_modalities(
        self,
        states: Mapping[str, ModalityState],
        request: DiffusionRequest,
    ) -> Mapping[str, object]:
        video_latents = states["video"].latent
        audio_latents = states["audio"].latent
        if bool(request.inputs.get("return_latent", False)):
            return {
                "video": video_latents,
                "audio_latents": audio_latents,
                "audio_sampling_rate": self.audio_codec.sample_rate,
            }

        geometry = resolve_sana_video25_geometry(
            request,
            video_channels=video_latents.shape[1],
            audio_channels=audio_latents.shape[-1],
            audio_sample_rate=self.audio_codec.sample_rate,
            audio_hop_length=self.audio_codec.hop_length,
        )
        # Decode audio first, matching upstream staged memory order, then decode video.
        waveform = self.audio_codec.decode(audio_latents, num_samples=geometry.num_audio_samples)
        video = self.video_codec.decode(video_latents, request)
        trim = bool(request.inputs.get("trim_closing_frame", self.trim_closing_frame))
        if trim and video.ndim == 5 and video.shape[2] > 1:
            video = video[:, :, :-1]
        return {
            "video": video,
            "audio": waveform,
            "audio_sampling_rate": self.audio_codec.sample_rate,
            "audio_latents": audio_latents,
        }


def build_sana_video25_media_decoder(context: ComponentBuildContext) -> SanaVideo25MediaDecoder:
    """Build the SANA-Video 2.5 LTX-2.3 video + MiniMax-H3 stereo audio decoder."""

    options = context.component_options
    raw_offload = options.get("offload")
    offload = context.policy.offload.mode is not OffloadMode.NONE if raw_offload is None else bool(raw_offload)
    video_codec = load_diffusers_ltx2_tensor_video_codec(
        context.require_checkpoint("video_vae"),
        context.policy,
        tiled=bool(options.get("tiled", False)),
        offload=offload,
    )
    audio_codec = load_stereo_audio_vae_codec(
        context.require_checkpoint("audio_vae"),
        compute_device=context.policy.device,
        offload=offload,
    )
    return SanaVideo25MediaDecoder(
        video_codec,
        audio_codec,
        trim_closing_frame=bool(options.get("trim_closing_frame", True)),
    )


__all__ = [
    "SanaVideo25MediaDecoder",
    "StereoAudioVAECodec",
    "build_sana_video25_media_decoder",
    "load_stereo_audio_vae_codec",
]

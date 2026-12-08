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

"""Joint video-audio latent geometry and reproducible initialization for SANA-Video 2.5."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ...components import ComponentBuildContext
from ...contracts import DiffusionRequest, ModalityState
from ...runners.joint_multimodal import MultiModalInitialization, MultiModalLatentInitializer

AUDIO_SEED_OFFSET = 0x9E3779B97F4A7C15


@dataclass(frozen=True, slots=True)
class SanaVideo25Geometry:
    """Resolved video latent, audio latent, and waveform dimensions for one request."""

    video_shape: tuple[int, int, int, int, int]
    audio_shape: tuple[int, int, int]
    fps: float
    duration_seconds: float
    num_audio_samples: int


def resolve_sana_video25_geometry(
    request: DiffusionRequest,
    *,
    video_channels: int = 128,
    audio_channels: int = 64,
    spatial_stride: int = 32,
    temporal_stride: int = 8,
    audio_sample_rate: int = 32000,
    audio_hop_length: int = 800,
) -> SanaVideo25Geometry:
    """Validate geometry and compute aligned video/audio latent shapes.

    Supports either an explicit ``request.inputs["duration"]`` (seconds,
    matching upstream ``inference_sana_video25.py``) or ``request.num_frames``
    (both ``8*k + 1`` closing-frame counts such as ``121`` and ``8*k`` output
    frame counts such as ``120`` for 5s @ 24fps).
    """

    if request.height % spatial_stride != 0 or request.width % spatial_stride != 0:
        raise ValueError(
            f"SANA-Video 2.5 height and width must be divisible by {spatial_stride}, "
            f"got {request.height}x{request.width}"
        )
    fps = float(request.inputs.get("fps", 24.0))
    if fps <= 0.0:
        raise ValueError(f"SANA-Video 2.5 fps must be positive, got {fps!r}")

    tokens_per_second = audio_sample_rate / audio_hop_length
    raw_duration = request.inputs.get("duration")
    if raw_duration is not None:
        duration_seconds = float(raw_duration)
        if duration_seconds <= 0.0:
            raise ValueError(f"SANA-Video 2.5 duration must be positive, got {duration_seconds!r}")
        latent_frames = int(duration_seconds * fps) // temporal_stride + 1
    else:
        num_frames = int(request.num_frames)
        if (num_frames - 1) % temporal_stride == 0:
            latent_frames = (num_frames - 1) // temporal_stride + 1
            effective_frames = max(1, num_frames - 1) if num_frames > 1 else 1
            duration_seconds = effective_frames / fps
        elif num_frames % temporal_stride == 0:
            latent_frames = num_frames // temporal_stride + 1
            duration_seconds = num_frames / fps
        else:
            raise ValueError(
                f"SANA-Video 2.5 num_frames must be divisible by {temporal_stride} or of the form "
                f"{temporal_stride}*k + 1 (for example 121 or 120 for 5s at 24fps), got {num_frames}"
            )

    audio_tokens = max(1, round(duration_seconds * tokens_per_second))
    num_audio_samples = max(1, round(duration_seconds * audio_sample_rate))
    video_shape = (
        request.batch_size,
        int(video_channels),
        latent_frames,
        request.height // spatial_stride,
        request.width // spatial_stride,
    )
    audio_shape = (request.batch_size, audio_tokens, int(audio_channels))
    return SanaVideo25Geometry(
        video_shape=video_shape,
        audio_shape=audio_shape,
        fps=fps,
        duration_seconds=duration_seconds,
        num_audio_samples=num_audio_samples,
    )


def _device_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError):
        generator = torch.Generator(device=device.type)
    return generator.manual_seed(int(seed))


def initial_sana_video25_noise(
    video_shape: tuple[int, int, int, int, int],
    audio_shape: tuple[int, int, int],
    *,
    seed: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Generate independent float32 noise tensors matching SANA-Video 2.5 seeding."""

    video_seed = int(seed) % (2**64)
    audio_seed = (video_seed + AUDIO_SEED_OFFSET) % (2**64)
    video = torch.randn(
        video_shape,
        device=device,
        dtype=torch.float32,
        generator=_device_generator(device, video_seed),
    )
    audio = torch.randn(
        audio_shape,
        device=device,
        dtype=torch.float32,
        generator=_device_generator(device, audio_seed),
    )
    return video, audio


class SanaVideo25LatentInitializer(MultiModalLatentInitializer):
    """Initialize coupled video and stereo-audio noise latents for SANA-Video 2.5."""

    def __init__(
        self,
        *,
        video_channels: int = 128,
        audio_channels: int = 64,
        spatial_stride: int = 32,
        temporal_stride: int = 8,
        audio_sample_rate: int = 32000,
        audio_hop_length: int = 800,
    ) -> None:
        self.video_channels = int(video_channels)
        self.audio_channels = int(audio_channels)
        self.spatial_stride = int(spatial_stride)
        self.temporal_stride = int(temporal_stride)
        self.audio_sample_rate = int(audio_sample_rate)
        self.audio_hop_length = int(audio_hop_length)

    def initialize_modalities(
        self,
        request: DiffusionRequest,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MultiModalInitialization:
        del generator, dtype
        geometry = resolve_sana_video25_geometry(
            request,
            video_channels=self.video_channels,
            audio_channels=self.audio_channels,
            spatial_stride=self.spatial_stride,
            temporal_stride=self.temporal_stride,
            audio_sample_rate=self.audio_sample_rate,
            audio_hop_length=self.audio_hop_length,
        )
        video, audio = initial_sana_video25_noise(
            geometry.video_shape,
            geometry.audio_shape,
            seed=request.sampling.seed,
            device=device,
        )
        empty = torch.empty(0, device=device, dtype=torch.float32)
        states = {
            "video": ModalityState(latent=video, denoise_mask=empty, positions=empty, clean_latent=empty),
            "audio": ModalityState(latent=audio, denoise_mask=empty, positions=empty, clean_latent=empty),
        }
        fps_tensor = torch.full((request.batch_size,), float(geometry.fps), device=device, dtype=torch.float32)
        return MultiModalInitialization(
            states=states,
            conditioning={"fps": fps_tensor},
        )


def build_sana_video25_initializer(context: ComponentBuildContext) -> SanaVideo25LatentInitializer:
    """Build the SANA-Video 2.5 joint video-audio latent initializer."""

    options = context.component_options
    return SanaVideo25LatentInitializer(
        video_channels=int(options.get("video_channels", 128)),
        audio_channels=int(options.get("audio_channels", 64)),
        spatial_stride=int(options.get("spatial_stride", 32)),
        temporal_stride=int(options.get("temporal_stride", 8)),
        audio_sample_rate=int(options.get("audio_sample_rate", 32000)),
        audio_hop_length=int(options.get("audio_hop_length", 800)),
    )


__all__ = [
    "AUDIO_SEED_OFFSET",
    "SanaVideo25Geometry",
    "SanaVideo25LatentInitializer",
    "build_sana_video25_initializer",
    "initial_sana_video25_noise",
    "resolve_sana_video25_geometry",
]

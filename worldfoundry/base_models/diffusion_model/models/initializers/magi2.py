# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/pipeline/pipeline.py),
# released under the MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: adapted to WorldFoundry's MultiModalLatentInitializer
# contract for T2V, I2V (frame-0 clean hold), and R2V requests.

"""Joint video-audio geometry and deterministic host-seeded initialization for MAGI-2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor

from ...components import ComponentBuildContext
from ...contracts import DiffusionRequest, ModalityState
from ...runners.joint_multimodal import MultiModalInitialization, MultiModalLatentInitializer
from ..representations.magi2.sequence import (
    MAGI2_ASPECT_RATIOS,
    MAGI2_FRAME_RATES,
    MAGI2_SIZES,
    latent_lengths,
    tail_frames,
)


@dataclass(frozen=True, slots=True)
class Magi2Geometry:
    """Resolved pixel and latent dimensions for one MAGI-2 generation request."""

    width: int
    height: int
    fps: float
    seconds: float
    vae_stride: tuple[int, int, int]
    video_latent_frames: int
    audio_latent_frames: int
    video_shape: tuple[int, int, int, int, int]
    audio_shape: tuple[int, int, int]
    tail_frames: int


def resolve_magi2_geometry(
    request: DiffusionRequest,
    *,
    video_channels: int = 48,
    audio_channels: int = 64,
    vae_stride: tuple[int, int, int] = (4, 16, 16),
) -> Magi2Geometry:
    """Validate geometry and compute aligned video/audio latent shapes for MAGI-2.

    Supports either upstream ``resolution`` / ``aspect_ratio`` presets (``720p`` /
    ``540p`` across ``16:9``, ``9:16``, ``4:3``, ``3:4``, ``1:1``, ``21:9``) or
    explicit ``request.width`` / ``request.height`` multiples of 16, together with
    ``seconds`` / ``duration`` or ``request.num_frames``.
    """
    if request.batch_size != 1:
        raise ValueError(f"MAGI-2 supports batch_size=1 per request, got {request.batch_size}")

    fps = float(cast(Any, request.inputs.get("fps", 25.0)))
    if fps not in MAGI2_FRAME_RATES:
        raise ValueError(f"fps {fps!r} not in {list(MAGI2_FRAME_RATES)}")

    resolution = request.inputs.get("resolution")
    aspect_ratio = request.inputs.get("aspect_ratio")
    if resolution is not None or aspect_ratio is not None:
        res = str(resolution or "720p")
        ratio = str(aspect_ratio or "16:9")
        if res not in MAGI2_SIZES:
            raise ValueError(f"resolution {res!r} not in {list(MAGI2_SIZES)}")
        if ratio not in MAGI2_ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {ratio!r} not in {list(MAGI2_ASPECT_RATIOS)}")
        width, height = MAGI2_SIZES[res][ratio]
    else:
        width, height = int(request.width), int(request.height)
        if height % vae_stride[1] != 0 or width % vae_stride[2] != 0:
            raise ValueError(
                f"MAGI-2 height and width must be divisible by ({vae_stride[1]}, {vae_stride[2]}), got {height}x{width}"
            )

    raw_seconds = request.inputs.get("seconds", request.inputs.get("duration"))
    seconds = float(cast(Any, raw_seconds)) if raw_seconds is not None else float(request.num_frames) / fps

    video_t, audio_t = latent_lengths(seconds, fps, vae_stride[0])
    video_shape = (
        request.batch_size,
        int(video_channels),
        video_t,
        height // vae_stride[1],
        width // vae_stride[2],
    )
    audio_shape = (request.batch_size, audio_t, int(audio_channels))
    return Magi2Geometry(
        width=width,
        height=height,
        fps=fps,
        seconds=seconds,
        vae_stride=vae_stride,
        video_latent_frames=video_t,
        audio_latent_frames=audio_t,
        video_shape=video_shape,
        audio_shape=audio_shape,
        tail_frames=tail_frames(fps),
    )


def sample_magi2_noise(
    shape: tuple[int, ...],
    *,
    seed: int,
    stream: str,
    device: torch.device | str,
) -> Tensor:
    """Draw deterministic fp32 standard-normal noise on CPU from ``sha256(f"{seed}:{stream}")``."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _normalize_first_frame_latent(first_frame: Tensor, expected_shape: tuple[int, int, int, int, int]) -> Tensor:
    """Normalize ``[C, 1, H, W]`` or ``[1, C, 1, H, W]`` into ``[1, C, 1, H, W]``."""
    if first_frame.ndim == 4:
        first_frame = first_frame.unsqueeze(0)
    if first_frame.ndim != 5:
        raise ValueError(f"MAGI-2 first_frame latent must be 4D or 5D, got shape {tuple(first_frame.shape)}")
    expected_single = (expected_shape[0], expected_shape[1], 1, expected_shape[3], expected_shape[4])
    if tuple(first_frame.shape) != expected_single:
        raise ValueError(
            f"MAGI-2 first_frame latent shape {tuple(first_frame.shape)} does not match expected {expected_single}"
        )
    return first_frame


class Magi2LatentInitializer(MultiModalLatentInitializer):
    """Initialize coupled MAGI-2 video/audio noise latents and optional I2V first-frame mask."""

    def __init__(
        self,
        *,
        video_channels: int = 48,
        audio_channels: int = 64,
        vae_stride: tuple[int, int, int] = (4, 16, 16),
    ) -> None:
        self.video_channels = int(video_channels)
        self.audio_channels = int(audio_channels)
        self.vae_stride = (int(vae_stride[0]), int(vae_stride[1]), int(vae_stride[2]))

    def initialize_modalities(
        self,
        request: DiffusionRequest,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MultiModalInitialization:
        del generator, dtype
        geometry = resolve_magi2_geometry(
            request,
            video_channels=self.video_channels,
            audio_channels=self.audio_channels,
            vae_stride=self.vae_stride,
        )
        video = sample_magi2_noise(geometry.video_shape, seed=request.sampling.seed, stream="base_video", device=device)
        audio = sample_magi2_noise(geometry.audio_shape, seed=request.sampling.seed, stream="base_audio", device=device)

        empty = torch.empty(0, device=device, dtype=torch.float32)
        raw_first = request.inputs.get(
            "_encoded_first_frame",
            request.inputs.get("first_frame_latent"),
        )
        if raw_first is None and isinstance(request.inputs.get("first_frame"), Tensor):
            raw_first = request.inputs["first_frame"]

        has_first_frame = isinstance(raw_first, Tensor)
        if has_first_frame:
            first_frame = _normalize_first_frame_latent(raw_first, geometry.video_shape).to(video)
            video = torch.cat([first_frame, video[:, :, 1:]], dim=2)
            clean_latent = torch.zeros_like(video)
            clean_latent[:, :, :1] = first_frame
            denoise_mask = torch.ones(
                (geometry.video_shape[0], 1, geometry.video_latent_frames, 1, 1),
                device=device,
                dtype=video.dtype,
            )
            denoise_mask[:, :, 0] = 0.0
            video_state = ModalityState(
                latent=video,
                denoise_mask=denoise_mask,
                positions=empty,
                clean_latent=clean_latent,
            )
        else:
            video_state = ModalityState(latent=video, denoise_mask=empty, positions=empty, clean_latent=empty)

        audio_state = ModalityState(latent=audio, denoise_mask=empty, positions=empty, clean_latent=empty)
        return MultiModalInitialization(
            states={"video": video_state, "audio": audio_state},
            conditioning={
                "fps": geometry.fps,
                "vae_stride": geometry.vae_stride,
                "has_first_frame": has_first_frame,
            },
        )


def build_magi2_initializer(context: ComponentBuildContext) -> Magi2LatentInitializer:
    """Build the MAGI-2 joint video-audio latent initializer."""
    options = context.component_options
    raw_stride: Any = options.get("vae_stride", (4, 16, 16))
    vae_stride = (int(raw_stride[0]), int(raw_stride[1]), int(raw_stride[2]))
    return Magi2LatentInitializer(
        video_channels=int(cast(Any, options.get("video_channels", 48))),
        audio_channels=int(cast(Any, options.get("audio_channels", 64))),
        vae_stride=vae_stride,
    )


__all__ = [
    "Magi2Geometry",
    "Magi2LatentInitializer",
    "build_magi2_initializer",
    "resolve_magi2_geometry",
    "sample_magi2_noise",
]

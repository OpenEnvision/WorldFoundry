# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/pipeline/pipeline.py),
# released under the MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: adapted to WorldFoundry's MultiModalLatentDecoder
# contract with reusable image/frame encoding helpers.

"""Joint video-audio media codec and native decoder for MAGI-2.

Combines:
* :class:`TurboVAED` (default fast video decoder) or :class:`Wan2_2_VAE` (video encoder
  and optional video decoder);
* :class:`Magi2EarAudioVAE` (44.1 kHz stereo εar-VAE with MAGI-2 latent stats).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from ....components import ComponentBuildContext
from ....contracts import DiffusionRequest, ModalityState
from ....loaders import CheckpointSpec, NativeCheckpointResolver
from ....optimizations import OffloadMode
from ....runners.multistage import MultiModalLatentDecoder
from ...networks.magi2 import parallel
from ...representations.magi2.references import load_image
from ...representations.magi2.sequence import resizecrop, tail_frames
from .ear_vae import Magi2EarAudioVAE
from .video_vae import Wan2_2_VAE, get_vae2_2

if TYPE_CHECKING:
    from .turbo_decoder import TurboVAED

# Frames converted to uint8 per GPU chunk after decoding.
_DECODE_CHUNK = 16


def frames_to_vae_input(frames: np.ndarray, device: torch.device | str) -> Tensor:
    """Convert ``[T, H, W, 3]`` uint8 frames to ``[1, 3, T, H, W]`` fp32 in ``[-1, 1]``."""
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1.0)


@torch.no_grad()
def encode_first_frame(
    video_vae: Wan2_2_VAE,
    image_source: str | Path | Image.Image,
    width: int,
    height: int,
    device: torch.device | str,
) -> Tensor:
    """Encode a first-frame image into ``[48, 1, H/16, W/16]`` latent (center-cropped + LANCZOS)."""
    image = resizecrop(load_image(image_source), height, width).resize((width, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
    pixels = (2.0 * pixels - 1.0).to(device, torch.bfloat16)
    return video_vae.encode(pixels[None, :, None].float())[0]


@torch.no_grad()
def encode_video_frames(
    video_vae: Wan2_2_VAE,
    frames: np.ndarray,
    device: torch.device | str,
) -> Tensor:
    """Encode ``[T, H, W, 3]`` uint8 frames into ``[48, t, h, w]`` video latent."""
    return video_vae.encode(frames_to_vae_input(frames, device))[0]


def _resolve_video_vae_file(checkpoint: CheckpointSpec) -> Path:
    materialized = NativeCheckpointResolver().materialize(checkpoint)
    for path in materialized.paths:
        if path.is_file():
            return path
    candidate = materialized.root / "Wan2.2_VAE.pth"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Wan2.2_VAE.pth not found under {materialized.root}")


def _resolve_turbo_vae_dir(checkpoint: CheckpointSpec) -> Path:
    materialized = NativeCheckpointResolver().materialize(checkpoint)
    root = materialized.root
    if (root / "config.json").is_file() and (root / "model.safetensors").is_file():
        return root
    nested = root / "turbo_vae"
    if (nested / "config.json").is_file() and (nested / "model.safetensors").is_file():
        return nested
    raise FileNotFoundError(f"MAGI-2 TurboVAED config.json/model.safetensors not found under {root}")


class Magi2MediaDecoder(MultiModalLatentDecoder):
    """Decode coupled MAGI-2 video and 44.1 kHz stereo audio latents.

    Matches upstream distributed placement: when ``world_size > 1``, only rank 0
    holds and runs the VAEs; non-main ranks return the denoised latents as
    placeholders without decoding.
    """

    def __init__(
        self,
        *,
        turbo_vae: TurboVAED | None = None,
        video_vae: Wan2_2_VAE | None = None,
        audio_vae: Magi2EarAudioVAE | None = None,
        video_decoder: Literal["turbo", "wan"] = "turbo",
        device: torch.device | str = "cuda",
        offload_after_call: bool = False,
    ) -> None:
        if video_decoder not in ("turbo", "wan"):
            raise ValueError(f"MAGI-2 video_decoder must be 'turbo' or 'wan', got {video_decoder!r}")
        self.turbo_vae = turbo_vae
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.video_decoder: Literal["turbo", "wan"] = video_decoder
        self.device = torch.device(device)
        self.offload_after_call = bool(offload_after_call)

    def _decode_video_tensor(
        self,
        latent: Tensor,
        *,
        decoder_kind: Literal["turbo", "wan"],
        tail: int,
    ) -> Tensor:
        """Decode ``[B, 48, T, H, W]`` (or ``[48, T, H, W]``) into ``[B, 3, T' + tail, H', W']``."""
        batch_latent = latent.unsqueeze(0) if latent.ndim == 4 else latent
        if decoder_kind == "turbo":
            if self.turbo_vae is None:
                raise RuntimeError("MAGI-2 TurboVAED decoder is not loaded")
            if self.offload_after_call:
                self.turbo_vae.to(self.device)
            try:
                dtype = next(self.turbo_vae.parameters()).dtype
                video = self.turbo_vae.decode(batch_latent.to(device=self.device, dtype=dtype)).float()
            finally:
                if self.offload_after_call:
                    self.turbo_vae.to("cpu")
                    if self.device.type == "cuda" and torch.cuda.is_available():
                        with torch.cuda.device(self.device):
                            torch.cuda.empty_cache()
        else:
            if self.video_vae is None:
                raise RuntimeError("MAGI-2 Wan2.2 video VAE is not loaded")
            if self.offload_after_call:
                self.video_vae.to(self.device)
            try:
                video = self.video_vae.decode(batch_latent.to(device=self.device, dtype=torch.float32)).float()
            finally:
                if self.offload_after_call:
                    self.video_vae.to("cpu")
                    if self.device.type == "cuda" and torch.cuda.is_available():
                        with torch.cuda.device(self.device):
                            torch.cuda.empty_cache()
        if tail > 0 and video.ndim == 5 and video.shape[2] > 0:
            video = torch.cat([video, video[:, :, -1:].repeat(1, 1, tail, 1, 1)], dim=2)
        return video.clamp(-1.0, 1.0)

    @torch.no_grad()
    def decode_video_to_uint8(
        self,
        latent: Tensor,
        *,
        tail: int = 0,
        decoder_kind: Literal["turbo", "wan"] | None = None,
    ) -> np.ndarray:
        """Decode ``[48, T, H, W]`` (or ``[1, 48, T, H, W]``) into ``[T' + tail, H', W', 3]`` uint8."""
        kind = decoder_kind or self.video_decoder
        video = self._decode_video_tensor(latent, decoder_kind=kind, tail=0)[0]
        chunks: list[Tensor] = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

    @torch.no_grad()
    def decode(self, latents: Tensor, request: DiffusionRequest) -> Tensor:
        """Satisfy :class:`~....contracts.LatentDecoder` for video-only decoding."""
        if bool(request.inputs.get("return_latent", request.inputs.get("return_latents", False))):
            return latents
        if not parallel.is_main():
            return latents
        fps = float(cast(Any, request.inputs.get("fps", 25.0)))
        decoder_kind = str(request.inputs.get("video_decoder", self.video_decoder))
        if decoder_kind not in ("turbo", "wan"):
            raise ValueError(f"MAGI-2 video_decoder must be 'turbo' or 'wan', got {decoder_kind!r}")
        return self._decode_video_tensor(
            latents,
            decoder_kind=decoder_kind,  # type: ignore[arg-type]
            tail=tail_frames(fps),
        )

    @torch.no_grad()
    def decode_modalities(
        self,
        states: Mapping[str, ModalityState],
        request: DiffusionRequest,
    ) -> Mapping[str, object]:
        """Decode coupled ``video`` and ``audio`` modality states into tensors and metadata."""
        video_latents = states["video"].latent
        audio_latents = states["audio"].latent
        fps = float(cast(Any, request.inputs.get("fps", 25.0)))
        sample_rate = self.audio_vae.sample_rate if self.audio_vae is not None else Magi2EarAudioVAE.sample_rate

        if bool(request.inputs.get("return_latent", request.inputs.get("return_latents", False))):
            return {
                "video": video_latents,
                "audio_latents": audio_latents,
                "audio_sampling_rate": sample_rate,
                "fps": fps,
            }
        if not parallel.is_main():
            return {
                "video": video_latents,
                "audio_latents": audio_latents,
                "audio_sampling_rate": sample_rate,
                "fps": fps,
                "is_main_rank": False,
            }

        decoder_kind = str(request.inputs.get("video_decoder", self.video_decoder))
        if decoder_kind not in ("turbo", "wan"):
            raise ValueError(f"MAGI-2 video_decoder must be 'turbo' or 'wan', got {decoder_kind!r}")

        video = self._decode_video_tensor(
            video_latents,
            decoder_kind=decoder_kind,  # type: ignore[arg-type]
            tail=tail_frames(fps),
        )
        artifacts: dict[str, object] = {
            "video": video,
            "audio_sampling_rate": sample_rate,
            "fps": fps,
            "audio_latents": audio_latents,
            "video_latents": video_latents,
        }
        if self.audio_vae is not None:
            artifacts["audio"] = self.audio_vae.decode(audio_latents).float()
        return artifacts


def build_magi2_media_decoder(context: ComponentBuildContext) -> Magi2MediaDecoder:
    """Build the MAGI-2 TurboVAED/Wan2.2 video + εar-VAE audio decoder on rank 0."""
    options = context.component_options
    video_decoder = str(options.get("video_decoder", "turbo"))
    if video_decoder not in ("turbo", "wan"):
        raise ValueError(f"MAGI-2 video_decoder must be 'turbo' or 'wan', got {video_decoder!r}")

    device = context.policy.device
    raw_offload = options.get("offload")
    offload = context.policy.offload.mode is not OffloadMode.NONE if raw_offload is None else bool(raw_offload)
    if not parallel.is_main():
        return Magi2MediaDecoder(
            video_decoder=video_decoder,  # type: ignore[arg-type]
            device=device,
            offload_after_call=offload,
        )

    turbo_vae: TurboVAED | None = None
    video_vae: Wan2_2_VAE | None = None
    audio_vae: Magi2EarAudioVAE | None = None

    turbo_ckpt = context.checkpoint("turbo_vae")
    if video_decoder == "turbo" and turbo_ckpt is not None:
        from .turbo_decoder import load_turbo_vaed_safetensors

        turbo_dir = _resolve_turbo_vae_dir(turbo_ckpt)
        turbo_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        turbo_vae = load_turbo_vaed_safetensors(
            turbo_dir,
            device="cpu" if offload else device,
            weight_dtype=turbo_dtype,
        )

    video_ckpt = context.checkpoint("video_vae")
    if (video_decoder == "wan" or bool(options.get("load_video_vae", False))) and video_ckpt is not None:
        video_file = _resolve_video_vae_file(video_ckpt)
        video_vae = get_vae2_2(
            str(video_file),
            device="cpu" if offload else device,
            weight_dtype=torch.float32,
        )

    audio_ckpt = context.checkpoint("audio_vae")
    stats_ckpt = context.checkpoint("audio_latent_stats")
    if audio_ckpt is not None and stats_ckpt is not None:
        audio_mat = NativeCheckpointResolver().materialize(audio_ckpt)
        stats_mat = NativeCheckpointResolver().materialize(stats_ckpt)
        audio_src = audio_mat.paths[0] if audio_mat.paths and audio_mat.paths[0].is_file() else audio_mat.root
        stats_src = stats_mat.paths[0] if stats_mat.paths and stats_mat.paths[0].is_file() else stats_mat.root
        audio_vae = Magi2EarAudioVAE.from_pretrained(
            audio_src,
            stats_src,
            device=device,
            offload_after_call=bool(device.type != "cpu" and offload),
        )

    return Magi2MediaDecoder(
        turbo_vae=turbo_vae,
        video_vae=video_vae,
        audio_vae=audio_vae,
        video_decoder=video_decoder,  # type: ignore[arg-type]
        device=device,
        offload_after_call=bool(device.type != "cpu" and offload),
    )


__all__ = [
    "Magi2MediaDecoder",
    "build_magi2_media_decoder",
    "encode_first_frame",
    "encode_video_frames",
    "frames_to_vae_input",
]

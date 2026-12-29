# Copyright (c) 2020 Phil Wang
# Copyright (c) 2023 Stability AI
# Copyright (c) 2023-present, Descript
# Copyright (c) 2024 NVIDIA CORPORATION.
# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
# Modifications Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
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
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/model/ear_vae.py),
# adapted from εar-VAE (Apache-2.0), stable-audio-tools (MIT), x-transformers
# (MIT), BigVGAN (MIT), and descript-audio-codec (MIT).
# Modified by WorldFoundry: integrated into worldfoundry.base_models.diffusion_model
# with portable SDPA fallback when FlashAttention is unavailable or running on CPU.

"""The εar-VAE audio VAE used by MAGI-2: 44.1 kHz stereo <-> 64-channel latents at 1/1024 rate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import reduce
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

# Published weights use legacy ``torch.nn.utils.weight_norm`` (``weight_g`` / ``weight_v``).
from torch.nn.utils import weight_norm


def _flash_attn_func():
    try:
        from flash_attn import flash_attn_func
    except (ImportError, OSError):
        return None
    return flash_attn_func


# ---------------------------------------------------------------------------
# Convolutional encoder / decoder (Oobleck)
# ---------------------------------------------------------------------------


def WNConv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    """``x + (1 / beta) * sin^2(alpha * x)`` per channel with log-scale parameters."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        # Note: upstream shares one SnakeBeta module between layers.0 and layers.2;
        # preserving this preserves exact ear_vae_44k.pyt state-dict keys.
        act = SnakeBeta(channels)
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            act,
            WNConv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act,
            WNConv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ResidualUnit(in_channels, dilation=1),
            ResidualUnit(in_channels, dilation=3),
            ResidualUnit(in_channels, dilation=9),
            SnakeBeta(in_channels),
            WNConv1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            WNConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckEncoder(nn.Module):
    """``[B, in_channels, S] -> [B, latent_dim, S / prod(strides)]``."""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        latent_dim: int,
        c_mults: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1, *c_mults]]
        layers: list[nn.Module] = [WNConv1d(in_channels, widths[0], kernel_size=7, padding=3)]
        layers += [EncoderBlock(widths[i], widths[i + 1], strides[i]) for i in range(len(strides))]
        layers += [SnakeBeta(widths[-1]), WNConv1d(widths[-1], latent_dim, kernel_size=3, padding=1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    """``[B, latent_dim, A] -> [B, out_channels, A * prod(strides)]``."""

    def __init__(
        self,
        out_channels: int,
        channels: int,
        latent_dim: int,
        c_mults: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1, *c_mults]]
        layers: list[nn.Module] = [WNConv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [DecoderBlock(widths[i], widths[i - 1], strides[i - 1]) for i in range(len(strides), 0, -1)]
        layers += [SnakeBeta(widths[0]), WNConv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ---------------------------------------------------------------------------
# Latent transformer
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    @torch.amp.autocast("cuda", enabled=False)
    def forward_from_seq_len(self, seq_len: int) -> torch.Tensor:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.unflatten(-1, (2, -1))
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def apply_rotary_pos_emb(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    out_dtype = t.dtype
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]

    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * freqs.cos()) + (rotate_half(t) * freqs.sin())
    t, t_unrotated = t.to(out_dtype), t_unrotated.to(out_dtype)
    return torch.cat((t, t_unrotated), dim=-1)


class LayerNorm(nn.Module):
    """Bias-less layer norm with fixed zero bias buffer matching checkpoint keys."""

    beta: torch.Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class GLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, activation: nn.Module) -> None:
        super().__init__()
        self.act = activation
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * self.act(gate)


class FeedForward(nn.Module):
    """SwiGLU feed-forward preserving ``ff.0`` / ``ff.2`` checkpoint indices."""

    def __init__(self, dim: int, mult: float = 4) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(GLU(dim, inner_dim, nn.SiLU()), nn.Identity(), nn.Linear(inner_dim, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class Attention(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.num_heads = dim // dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))

        dtype = q.dtype
        freqs = rotary_pos_emb.to(torch.float32)
        q = apply_rotary_pos_emb(q.to(torch.float32), freqs).to(dtype)
        k = apply_rotary_pos_emb(k.to(torch.float32), freqs).to(dtype)

        fa_func = _flash_attn_func()
        if fa_func is not None and x.is_cuda:
            q_fa, k_fa, v_fa = (t.transpose(1, 2).to(torch.float16) for t in (q, k, v))
            out = fa_func(q_fa, k_fa, v_fa).to(dtype=x.dtype)
            return self.to_out(out.flatten(2))

        out = F.scaled_dot_product_attention(q, k, v).to(dtype=x.dtype)
        return self.to_out(out.transpose(1, 2).flatten(2))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.pre_norm = LayerNorm(dim)
        self.self_attn = Attention(dim, dim_heads)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), rotary_pos_emb)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    """``[B, N, dim] -> [B, N, dim]``."""

    def __init__(self, dim: int, depth: int, dim_heads: int) -> None:
        super().__init__()
        self.rotary_pos_emb = RotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList([TransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rotary_pos_emb = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rotary_pos_emb)
        return x


# ---------------------------------------------------------------------------
# The VAE and normalized wrapper
# ---------------------------------------------------------------------------


class EAR_VAE(nn.Module):
    """44.1 kHz stereo εar-VAE (downsampling ratio ``2 * 4 * 4 * 4 * 8 = 1024``)."""

    def __init__(
        self,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: Sequence[int] = (1, 2, 4, 8, 16),
        strides: Sequence[int] = (2, 4, 4, 4, 8),
        transformer_depth: int = 2,
        transformer_dim_heads: int = 32,
    ) -> None:
        super().__init__()
        c_mults_list, strides_list = list(c_mults), list(strides)
        self.latent_dim = latent_dim
        self.downsampling_ratio = math.prod(strides_list)
        self.encoder = OobleckEncoder(2, channels, 2 * latent_dim, c_mults_list, strides_list)
        self.transformers = ContinuousTransformer(latent_dim, depth=transformer_depth, dim_heads=transformer_dim_heads)
        self.decoder = OobleckDecoder(2, channels, latent_dim, c_mults_list, strides_list)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """``[B, 2, S]`` waveform -> ``[B, latent_dim, S / 1024]`` posterior mean."""
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """``[B, latent_dim, A]`` -> ``[B, 2, A * 1024]`` stereo waveform."""
        z = self.transformers(z.permute(0, 2, 1)).permute(0, 2, 1)
        return self.decoder(z)


def _resolve_ear_vae_weights(model_path: str | Path) -> Path:
    root = Path(model_path).expanduser()
    if root.is_file():
        return root
    for candidate in (root / "pretrained_weight" / "ear_vae_44k.pyt", root / "ear_vae_44k.pyt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"εar-VAE weights (ear_vae_44k.pyt) not found under {root}")


def _resolve_audio_stats_path(stats_path: str | Path) -> Path:
    root = Path(stats_path).expanduser()
    if root.is_file():
        return root
    candidate = root / "audio_latent_stats.safetensors"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"MAGI-2 audio_latent_stats.safetensors not found under {root}")


class Magi2EarAudioVAE(nn.Module):
    """εar-VAE between 44.1 kHz stereo waveforms and normalized 64-ch MAGI-2 audio latents."""

    sample_rate: int = 44100
    hop_length: int = 1024
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        vae: EAR_VAE,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        device: torch.device | str = "cpu",
        offload_after_call: bool = False,
    ) -> None:
        super().__init__()
        self.compute_device = torch.device(device)
        self.offload_after_call = bool(offload_after_call)
        self.vae = vae.eval().requires_grad_(False)
        self.register_buffer("mean", mean.float().reshape(1, -1, 1))
        self.register_buffer("std", std.float().reshape(1, -1, 1))
        if not self.offload_after_call:
            self.to(self.compute_device)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        stats_path: str | Path,
        device: torch.device | str = "cuda",
        *,
        offload_after_call: bool = False,
    ) -> Magi2EarAudioVAE:
        """Load ``ear_vae_44k.pyt`` and ``audio_latent_stats.safetensors``."""
        from safetensors.torch import load_file

        vae = EAR_VAE()
        weights = _resolve_ear_vae_weights(model_dir)
        state = torch.load(str(weights), map_location="cpu", weights_only=False)
        vae.load_state_dict(state)
        stats = load_file(str(_resolve_audio_stats_path(stats_path)))
        return cls(
            vae=vae,
            mean=stats["mean"],
            std=stats["std"],
            device=device,
            offload_after_call=offload_after_call,
        )

    def _activate(self) -> None:
        self.to(self.compute_device)

    def _deactivate(self) -> None:
        if not self.offload_after_call:
            return
        self.to("cpu")
        if self.compute_device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.compute_device):
                torch.cuda.empty_cache()

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode ``[2, S]`` -> ``[A, 64]`` or ``[B, 2, S]`` -> ``[B, A, 64]`` normalized latents."""
        unbatched = waveform.ndim == 2
        batch_wave = waveform.unsqueeze(0) if unbatched else waveform
        self._activate()
        try:
            latents = self.vae.encode(batch_wave.float().to(self.compute_device))
            normalized = ((latents - self.mean) / self.std).transpose(1, 2)
        finally:
            self._deactivate()
        return normalized[0] if unbatched else normalized

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode ``[A, 64]`` -> ``[2, S]`` or ``[B, A, 64]`` -> ``[B, 2, S]`` stereo waveform."""
        unbatched = latents.ndim == 2
        batch_latents = latents.unsqueeze(0) if unbatched else latents
        self._activate()
        try:
            z = batch_latents.transpose(1, 2).float().to(self.compute_device) * self.std + self.mean
            waveform = self.vae.decode(z)
        finally:
            self._deactivate()
        return waveform[0] if unbatched else waveform


__all__ = [
    "EAR_VAE",
    "GLU",
    "Attention",
    "ContinuousTransformer",
    "DecoderBlock",
    "EncoderBlock",
    "FeedForward",
    "LayerNorm",
    "Magi2EarAudioVAE",
    "OobleckDecoder",
    "OobleckEncoder",
    "ResidualUnit",
    "RotaryEmbedding",
    "SnakeBeta",
    "TransformerBlock",
    "WNConv1d",
    "WNConvTranspose1d",
    "apply_rotary_pos_emb",
    "rotate_half",
]

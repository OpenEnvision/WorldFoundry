# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/NVlabs/Sana (commit f348d414272a80c3786f8236a7e7098d69dfe404)
# for WorldFoundry native diffusion inference.

"""SANA-Video 2.5 joint video and audio flow transformer.

A 14.3B SANA-Video 2.0 vision tower and a 2.6B audio transformer run layer by
layer. In every layer, bidirectional AV Cross-Attention rotates queries and keys
by each token's timestamp in seconds so visual and audio events align in time.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from worldfoundry.core.attention import scaled_dot_product_attention as _worldfoundry_sdpa
from worldfoundry.core.nn.blocks.layers import Mlp

from .sana_video2 import SanaVideo2


@dataclass(frozen=True)
class AudioTransformerConfig:
    """Architecture schema for the 2.6B SANA-Video 2.5 stereo audio stream."""

    latent_channels: int = 64  # stereo: two 32-channel audio VAE latents per token
    hidden_size: int = 1408
    depth: int = 40
    num_heads: int = 22
    video_hidden_size: int = 4096
    text_channels: int = 15360
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    rope_time_scale: float = 40.0
    tokens_per_second: float = 40.0


def time_rope(x: torch.Tensor, seconds: torch.Tensor, theta: float, time_scale: float) -> torch.Tensor:
    """Rotate ``x`` of shape ``(B, heads, N, D)`` by timestamps ``seconds`` of shape ``(B, N)``."""
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1])
    phase = seconds.float()[:, None, :, None] * time_scale * inv
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def time_features(sigma: torch.Tensor) -> torch.Tensor:
    """Sinusoidal 128-dim noise-level features for the audio transformer."""
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(64, device=sigma.device) / 64)
    angles = sigma.float()[:, None] * 1000.0 * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), -1)


def video_token_seconds(thw: tuple[int, int, int], fps: torch.Tensor, temporal_stride: int) -> torch.Tensor:
    """Centers of causal-VAE latent frames: frame zero, then ``stride * k - (stride - 1) / 2``."""
    frames = torch.arange(thw[0], device=fps.device, dtype=torch.float32)
    centers = torch.where(frames == 0, frames, frames * temporal_stride - (temporal_stride - 1) / 2)
    return (centers[None] / fps[:, None]).repeat_interleave(thw[1] * thw[2], dim=1)


class GatedAttention(nn.Module):
    """Attention with RMS-normalized heads, a per-head output gate, and optional time RoPE."""

    def __init__(
        self,
        query_width: int,
        context_width: int,
        inner: int,
        heads: int,
        theta: float = 10000.0,
        time_scale: float = 40.0,
    ) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.theta, self.time_scale = theta, time_scale
        self.q = nn.Linear(query_width, inner, bias=False)
        self.k = nn.Linear(context_width, inner, bias=False)
        self.v = nn.Linear(context_width, inner, bias=False)
        self.out = nn.Linear(inner, query_width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.head_gate = nn.Linear(query_width, heads)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        query_seconds: torch.Tensor | None = None,
        key_seconds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        def split(value: torch.Tensor) -> torch.Tensor:
            return value.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        q, k, v = (self.q_norm(split(self.q(x))), self.k_norm(split(self.k(context))), split(self.v(context)))
        if query_seconds is not None:
            if key_seconds is None:
                raise ValueError("key_seconds must be provided whenever query_seconds is given")
            q = time_rope(q, query_seconds, self.theta, self.time_scale)
            k = time_rope(k, key_seconds, self.theta, self.time_scale)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        z = _worldfoundry_sdpa(q, k, v, attn_mask=mask)
        gate = 2 * self.head_gate(x).sigmoid().transpose(1, 2)[..., None]
        return self.out((z * gate).transpose(1, 2).flatten(-2))


class AVCrossAttention(nn.Module):
    """Bidirectional cross-attention between the audio and video streams.

    Both directions read the same inputs. Queries and keys are rotated by the time
    of each token in seconds so tokens occurring at the same moment align across
    streams. Each stream owns its own query/key modulation and output gate.
    """

    def __init__(
        self,
        audio_width: int,
        video_width: int,
        heads: int,
        theta: float = 10000.0,
        time_scale: float = 40.0,
    ) -> None:
        super().__init__()
        self.audio_table = nn.Parameter(torch.zeros(5, audio_width))
        self.video_table = nn.Parameter(torch.zeros(5, video_width))
        self.audio_norm = nn.LayerNorm(audio_width, elementwise_affine=False)
        self.video_norm = nn.LayerNorm(video_width, elementwise_affine=False)
        self.to_audio = GatedAttention(audio_width, video_width, audio_width, heads, theta, time_scale)
        self.to_video = GatedAttention(video_width, audio_width, audio_width, heads, theta, time_scale)

    def forward(
        self,
        audio: torch.Tensor,
        video: torch.Tensor,
        audio_mod: torch.Tensor,
        video_mod: torch.Tensor,
        audio_seconds: torch.Tensor,
        video_seconds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return gated ``(audio_update, video_update)``; modulation rows are ``k_scale, k_shift, q_scale, q_shift, gate``."""
        am, vm = audio_mod + self.audio_table[None], video_mod + self.video_table[None]
        an, vn = self.audio_norm(audio), self.video_norm(video)
        audio_query = an * (1 + am[:, 2, None]) + am[:, 3, None]
        video_key = vn * (1 + vm[:, 2, None]) + vm[:, 3, None]
        video_query = vn * (1 + vm[:, 0, None]) + vm[:, 1, None]
        audio_key = an * (1 + am[:, 0, None]) + am[:, 1, None]
        audio_update = self.to_audio(audio_query, video_key, None, audio_seconds, video_seconds)
        video_update = self.to_video(video_query, audio_key, None, video_seconds, audio_seconds)
        return am[:, 4, None] * audio_update, vm[:, 4, None] * video_update


class AudioBlock(nn.Module):
    """One audio layer executed jointly with the vision layer at the same depth."""

    def __init__(self, cfg: AudioTransformerConfig) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(9, d))  # (shift, scale, gate) x (attn, cross_attn, mlp)
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = GatedAttention(d, d, d, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.cross_attn = GatedAttention(d, d, d, cfg.num_heads)
        self.av_cross_attn = AVCrossAttention(
            d, cfg.video_hidden_size, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale
        )
        gelu = partial(nn.GELU, approximate="tanh")
        self.mlp = Mlp(d, int(d * cfg.mlp_ratio), act_layer=gelu, bias=False)

    def forward(
        self,
        a: torch.Tensor,
        modulation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text: torch.Tensor,
        text_mask: torch.Tensor,
        audio_seconds: torch.Tensor,
        video_seconds: torch.Tensor,
        video_block: nn.Module,
        h: torch.Tensor,
        y: torch.Tensor,
        t0: torch.Tensor,
        y_mask: object,
        thw: tuple[int, int, int],
        rope: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_mod, av_audio_mod, av_video_mod = modulation
        shift_scale_gate = (audio_mod + self.scale_shift_table[None]).unflatten(1, (3, 3))

        def modulate(norm: nn.Module, value: torch.Tensor, index: int) -> torch.Tensor:
            shift, scale, _ = shift_scale_gate[:, index].unbind(1)
            return norm(value) * (1 + scale[:, None]) + shift[:, None]

        def residual(value: torch.Tensor, delta: torch.Tensor, index: int) -> torch.Tensor:
            return value + shift_scale_gate[:, index, 2, None] * delta

        x = modulate(self.norm1, a, 0)
        a = residual(a, self.attn(x, x, None, audio_seconds, audio_seconds), 0)
        a = residual(a, self.cross_attn(modulate(self.norm2, a, 1), text, text_mask), 1)

        # Self- and text attention of the vision layer at the same depth.
        delta = video_block(h, y, t0, attn_res_sublayer="attn", mask=y_mask, THW=thw, rotary_emb=rope)

        audio_update, video_update = self.av_cross_attn(
            a, h + delta, av_audio_mod, av_video_mod, audio_seconds, video_seconds
        )
        delta = delta + video_update
        a = a + audio_update
        a = residual(a, self.mlp(modulate(self.norm3, a, 2)), 2)
        return delta, a


class AudioTransformer(nn.Module):
    """2.6B stereo audio stream paired layer-by-layer with the SANA-Video 2.5 vision tower."""

    def __init__(self, cfg: AudioTransformerConfig) -> None:
        super().__init__()
        self.config = cfg
        d, v = cfg.hidden_size, cfg.video_hidden_size
        self.x_embedder = nn.Linear(cfg.latent_channels, d)
        self.y_norm = nn.RMSNorm(cfg.text_channels)
        self.y_proj = nn.Linear(cfg.text_channels, d, bias=False)
        self.t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.video_t_embedder = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.t_block = nn.Linear(d, 9 * d)
        self.av_audio_affine, self.av_video_affine = nn.Linear(d, 4 * d), nn.Linear(d, 4 * v)
        self.av_audio_gate, self.av_video_gate = nn.Linear(d, d), nn.Linear(d, v)
        self.blocks = nn.ModuleList([AudioBlock(cfg) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.proj_out = nn.Linear(d, cfg.latent_channels)

    @property
    def dtype(self) -> torch.dtype:
        execution_dtype = getattr(self, "_worldfoundry_execution_dtype", None)
        if isinstance(execution_dtype, torch.dtype):
            return execution_dtype
        return self.x_embedder.weight.dtype

    def modulation(
        self,
        audio_sigma: torch.Tensor,
        video_sigma: torch.Tensor,
        dtype: torch.dtype,
        audio_gap: torch.Tensor | None = None,
        video_gap: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute audio AdaLN and cross-modal AV modulation tensors.

        In AV Cross-Attention, each stream's query/key affine follows its own
        noise level while its output gate follows the other stream's noise level.
        """
        d, v = self.config.hidden_size, self.config.video_hidden_size
        ta = self.t_embedder(time_features(audio_sigma).to(dtype))
        tv = self.video_t_embedder(time_features(video_sigma).to(dtype))
        t_delta = getattr(self, "t_delta_embedder", None)
        video_t_delta = getattr(self, "video_t_delta_embedder", None)
        if t_delta is not None:
            if audio_gap is None or video_gap is None:
                raise ValueError("The few-step model needs the target sigmas of both streams.")
            ta = ta + t_delta(time_features(audio_gap).to(dtype))
            tv = tv + video_t_delta(time_features(video_gap).to(dtype))
        ta, tv = F.silu(ta), F.silu(tv)
        audio_mod = self.t_block(ta).unflatten(-1, (9, d))
        av_audio = torch.cat((self.av_audio_affine(ta).unflatten(-1, (4, d)), self.av_audio_gate(tv)[:, None]), 1)
        av_video = torch.cat((self.av_video_affine(tv).unflatten(-1, (4, v)), self.av_video_gate(ta)[:, None]), 1)
        return audio_mod, av_audio, av_video


class TextProjection(nn.Module):
    """Per-layer RMS normalization of multi-layer text features followed by linear projection."""

    def __init__(self, in_channels: int, out_channels: int, group_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.group_channels, self.eps = group_channels, eps
        self.scale = math.sqrt(out_channels / in_channels)
        self.projection = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        grouped = x.unflatten(-1, (-1, self.group_channels))
        grouped = grouped * torch.rsqrt(grouped.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        x = self.projection(grouped.flatten(-2) * self.scale)
        return x * mask[..., None].to(x.dtype)


class SanaVideo25Vision(SanaVideo2):
    """SANA-Video 2.0 14B vision tower conditioned on multi-layer Qwen3-VL text features."""

    def __init__(self, text_channels: int = 15360, text_group_channels: int = 2560, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.text_conditioning_projection = TextProjection(text_channels, self.hidden_size, text_group_channels)
        # Classifier-free guidance uses the encoded empty prompt, so these unused buffers are dropped.
        del self.y_embedder.y_embedding
        del self.pos_embed

    def _prepare_condition(self, y: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, object]:
        if mask is None:
            raise ValueError("SanaVideo25Vision requires a text attention mask")
        y = self.text_conditioning_projection(y.to(self.dtype), mask)
        y = self.y_embedder.y_proj(y[:, None])
        if self.y_norm:
            y = self.attention_y_norm(y)
        mask_i16 = mask.to(torch.int16)
        if self.blocks[0].cross_attn.use_xformers:
            y = y.squeeze(1).masked_select(mask_i16.unsqueeze(-1) != 0).view(1, -1, y.shape[-1])
            return y, mask_i16.sum(dim=1).tolist()
        return y, mask_i16


class SanaVideo25Model(nn.Module):
    """Joint video-audio flow model predicting ``noise - clean`` for both streams."""

    def __init__(
        self,
        video: SanaVideo25Vision,
        audio_config: AudioTransformerConfig,
        temporal_stride: int = 8,
    ) -> None:
        super().__init__()
        if audio_config.depth != video.depth or audio_config.video_hidden_size != video.hidden_size:
            raise ValueError("Every audio layer pairs with one vision layer of the same width.")
        self.video = video
        self.audio = AudioTransformer(audio_config)
        self.temporal_stride = temporal_stride

    @property
    def is_fewstep(self) -> bool:
        """Return whether time-gap delta embedders are installed for few-step sampling."""
        return getattr(self.video, "delta_embedder", None) is not None

    def audio_seconds(self, batch: int, tokens: int, device: torch.device) -> torch.Tensor:
        rate = self.audio.config.tokens_per_second
        return ((torch.arange(tokens, device=device, dtype=torch.float32) + 0.5) / rate)[None].expand(batch, -1)

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        video_sigma: torch.Tensor,
        audio_sigma: torch.Tensor,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        fps: torch.Tensor,
        target_video_sigma: torch.Tensor | None = None,
        target_audio_sigma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict flow velocities ``(video_out, audio_out)`` in FP32.

        Args:
            video: ``(B, 128, T, H, W)`` video latents.
            audio: ``(B, N, 64)`` stereo-packed audio latents.
            video_sigma / audio_sigma: ``(B,)`` noise levels in ``[0, 1]``.
            text: ``(B, L, 15360)`` Qwen3-VL multi-layer features.
            text_mask: ``(B, L)`` boolean/integer valid-token mask.
            fps: ``(B,)`` frames per second for timestamp alignment.
            target_video_sigma / target_audio_sigma: ``(B,)`` target noise levels
                required by the few-step model and rejected by the base model.
        """
        fewstep = self.is_fewstep
        if fewstep != (target_video_sigma is not None and target_audio_sigma is not None):
            raise ValueError("Target sigmas are required by the few-step model and only accepted by it.")
        v, s = self.video, self.audio
        batch = video.shape[0]
        text_mask_bool = text_mask.bool()
        x = video.to(v.dtype)
        timestep = (video_sigma.float() * 1000).long().float()
        v.f, v.h, v.w = (x.shape[-3 + i] // v.patch_size[i] for i in range(3))
        thw = (v.f, v.h, v.w)
        x = v.x_embedder(x)
        rope_linear = v.rope_linear(thw, x.device) if v.rope_linear is not None else None
        rope_softmax = v.rope_softmax(thw, x.device) if v.rope_softmax is not None else None
        t = v.t_embedder(timestep)
        if fewstep:
            assert target_video_sigma is not None and target_audio_sigma is not None
            t = t + v.delta_embedder((video_sigma.float() - target_video_sigma.float()) * 1000).to(t.dtype)
        t0 = v.t_block(t)
        y, y_mask = v._prepare_condition(text, text_mask_bool)

        a = s.x_embedder(audio.to(s.dtype))
        audio_text = s.y_proj(s.y_norm(text.masked_fill(~text_mask_bool[..., None], 0).to(a.dtype)))
        gaps = (
            (audio_sigma - target_audio_sigma, video_sigma - target_video_sigma)
            if fewstep and target_audio_sigma is not None and target_video_sigma is not None
            else (None, None)
        )
        modulation = s.modulation(audio_sigma, video_sigma, a.dtype, *gaps)
        audio_seconds = self.audio_seconds(batch, audio.shape[1], audio.device)
        video_seconds = video_token_seconds(thw, fps.float().to(x.device), self.temporal_stride)

        sources = [x]
        partial_sum: torch.Tensor | None = None
        for index, (block, audio_block) in enumerate(zip(v.blocks, s.blocks, strict=True)):
            rope = rope_softmax if v.block_attention_types[index] == "softmax" else rope_linear
            delta, mlp, a = self._layer(
                v.attn_res,
                block,
                audio_block,
                y,
                t0,
                y_mask,
                thw,
                rope,
                modulation,
                audio_text,
                text_mask_bool,
                audio_seconds,
                video_seconds,
                sources,
                partial_sum,
                a,
            )
            partial_sum = delta + mlp if partial_sum is None else partial_sum + delta + mlp
            if (index + 1) % v.attn_res_block_size == 0 or index == len(v.blocks) - 1:
                sources.append(partial_sum)
                partial_sum = None

        x = v.attn_res.attend(v.attn_res.final_proj, sources)
        video_out = v._unpatchify(v.final_layer(x, t))
        audio_out = s.proj_out(s.norm_out(a))
        return video_out.float(), audio_out.float()

    @staticmethod
    def _layer(
        attn_res: nn.Module,
        block: nn.Module,
        audio_block: nn.Module,
        y: torch.Tensor,
        t0: torch.Tensor,
        y_mask: object,
        thw: tuple[int, int, int],
        rope: torch.Tensor | None,
        modulation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text: torch.Tensor,
        text_mask: torch.Tensor,
        audio_seconds: torch.Tensor,
        video_seconds: torch.Tensor,
        sources: list[torch.Tensor],
        partial_sum: torch.Tensor | None,
        a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = attn_res.attend(attn_res.attn_proj, sources, partial_sum)
        delta, a = audio_block(
            a, modulation, text, text_mask, audio_seconds, video_seconds, block, h, y, t0, y_mask, thw, rope
        )
        h = attn_res.attend(attn_res.mlp_proj, sources, delta if partial_sum is None else partial_sum + delta)
        mlp = block(h, t0, attn_res_sublayer="mlp", THW=thw)
        return delta, mlp, a


def SanaVideo25(**kwargs: object) -> SanaVideo25Model:
    """Build the released 16.92B SANA-Video 2.5 graph (14.32B vision + 2.60B audio)."""
    video = SanaVideo25Vision(
        depth=40,
        hidden_size=4096,
        num_heads=32,
        patch_size=(1, 1, 1),
        in_channels=128,
        caption_channels=4096,
        linear_head_dim=128,
        softmax_head_dim=256,
        class_dropout_prob=0.0,
        **kwargs,
    )
    return SanaVideo25Model(video, AudioTransformerConfig())


class SanaVideo25Module(SanaVideo25Model):
    """Config-constructible :class:`SanaVideo25Model` for :class:`NativeModuleLoader`."""

    def __init__(
        self,
        *,
        depth: int = 40,
        hidden_size: int = 4096,
        num_heads: int = 32,
        patch_size: tuple[int, int, int] = (1, 1, 1),
        in_channels: int = 128,
        caption_channels: int = 4096,
        text_channels: int = 15360,
        text_group_channels: int = 2560,
        linear_head_dim: int = 128,
        softmax_head_dim: int = 256,
        attn_res_block_size: int = 8,
        softmax_ratio: float = 0.25,
        audio_latent_channels: int = 64,
        audio_hidden_size: int = 1408,
        audio_num_heads: int = 22,
        audio_mlp_ratio: float = 4.0,
        rope_theta: float = 10000.0,
        rope_time_scale: float = 40.0,
        tokens_per_second: float = 40.0,
        temporal_stride: int = 8,
        fewstep: bool = False,
        use_xformers: bool | None = None,
    ) -> None:
        video = SanaVideo25Vision(
            text_channels=text_channels,
            text_group_channels=text_group_channels,
            depth=depth,
            hidden_size=hidden_size,
            num_heads=num_heads,
            patch_size=patch_size,
            in_channels=in_channels,
            caption_channels=caption_channels,
            linear_head_dim=linear_head_dim,
            softmax_head_dim=softmax_head_dim,
            attn_res_block_size=attn_res_block_size,
            softmax_ratio=softmax_ratio,
            class_dropout_prob=0.0,
        )
        audio_config = AudioTransformerConfig(
            latent_channels=audio_latent_channels,
            hidden_size=audio_hidden_size,
            depth=depth,
            num_heads=audio_num_heads,
            video_hidden_size=hidden_size,
            text_channels=text_channels,
            mlp_ratio=audio_mlp_ratio,
            rope_theta=rope_theta,
            rope_time_scale=rope_time_scale,
            tokens_per_second=tokens_per_second,
        )
        super().__init__(video, audio_config, temporal_stride=temporal_stride)
        if fewstep:
            enable_fewstep(self)
        if use_xformers is not None:
            from .sana_blocks import MultiHeadCrossAttention

            for child in self.modules():
                if isinstance(child, MultiHeadCrossAttention):
                    child.set_use_xformers(use_xformers)


# ----------------------------------------------------------------------------- LoRA

LORA_TARGETS = re.compile(
    r"^(video\.blocks\.\d+\.(attn|cross_attn|mlp)\.\w+"
    r"|audio\.blocks\.\d+\.(attn|cross_attn|av_cross_attn\.to_audio|av_cross_attn\.to_video|mlp)\.\w+)$"
)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper matching SANA-Video 2.5 LoRA checkpoint keys."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        if not self.lora_a.weight.is_meta:
            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def add_lora(model: SanaVideo25Model, rank: int = 32, alpha: float = 32.0) -> None:
    """Freeze ``model`` and attach LoRA adapters to all attention and MLP projections."""
    model.requires_grad_(False)
    targets = [name for name, m in model.named_modules() if isinstance(m, nn.Linear) and LORA_TARGETS.match(name)]
    for name in targets:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Fold LoRA updates into the base weights and remove the adapter wrappers."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            delta = module.lora_b.weight.float() @ module.lora_a.weight.float() * module.scale
            module.base.weight += delta.to(module.base.weight.dtype)
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            setattr(parent, name.rsplit(".", 1)[-1], module.base)


# ----------------------------------------------------------------------------- few-step topology


def enable_fewstep(model: SanaVideo25Model) -> None:
    """Install zero-initialized time-gap embedders for few-step SANA-Video 2.5 checkpoints."""
    if getattr(model.video, "delta_embedder", None) is not None:
        return
    pairs = (
        (model.video, "t_embedder", "delta_embedder"),
        (model.audio, "t_embedder", "t_delta_embedder"),
        (model.audio, "video_t_embedder", "video_t_delta_embedder"),
    )
    for owner, source, name in pairs:
        embedder = copy.deepcopy(getattr(owner, source))
        last = embedder.mlp[2] if hasattr(embedder, "mlp") else embedder[2]
        if not last.weight.is_meta:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        setattr(owner, name, embedder)


__all__ = [
    "LORA_TARGETS",
    "AVCrossAttention",
    "AudioBlock",
    "AudioTransformer",
    "AudioTransformerConfig",
    "GatedAttention",
    "LoRALinear",
    "SanaVideo25",
    "SanaVideo25Model",
    "SanaVideo25Module",
    "SanaVideo25Vision",
    "TextProjection",
    "add_lora",
    "enable_fewstep",
    "merge_lora",
    "time_features",
    "time_rope",
    "video_token_seconds",
]

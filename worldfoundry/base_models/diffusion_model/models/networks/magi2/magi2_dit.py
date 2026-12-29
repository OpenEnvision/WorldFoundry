# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/model/magi2.py and
# inference/common/magi2_config.py), released under the MAGI Model Community
# License Agreement v1.0.
# Modified by WorldFoundry: integrated into worldfoundry.base_models.diffusion_model
# with portable attention-with-sinks fallbacks (FlashAttention -> ATen FA ->
# bounded-memory PyTorch reference), optional per-layer CPU offload, and explicit
# dataclass architecture configs.

"""The MAGI-2 (482B MoE) diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers``
layers. Every layer maintains ``num_stream`` residual streams (manifold-constrained
hyper-connections, mHC) and consists of:

* attention: dense grouped-query attention over every valid token with a sigmoid
  output gate and learned per-head attention sinks;
* MLP: a dense SwiGLU7 MLP in the first and last layers, and a multi-head MoE in
  the interior layers.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text)
for their norms and projections. Parameter names and dtypes match the released
``sand-ai/MAGI-2`` checkpoints verbatim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from . import parallel

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

_REFERENCE_ATTN_MAX_SCORE_ELEMENTS = 16 * 1024 * 1024


# ---------------------------------------------------------------------------
# Architecture configuration (matches configs/magi2.json)
# ---------------------------------------------------------------------------


@dataclass
class Magi2MHCConfig:
    """Manifold-constrained hyper-connections: ``num_stream`` residual streams mixed around every branch."""

    num_stream: int = 4


@dataclass
class Magi2MoEConfig:
    """Multi-head MoE: hidden split into ``num_heads`` heads, each routed to ``top_k`` of ``num_experts``."""

    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: tuple[int, ...] = field(default_factory=lambda: tuple(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: int | None = 8192

    def __post_init__(self) -> None:
        self.moe_layers = tuple(int(layer) for layer in self.moe_layers)


@dataclass
class Magi2ModelConfig:
    """Architecture configuration for the MAGI-2 diffusion transformer (482B default)."""

    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    use_multimodal_rope: bool = True
    mhc_config: Magi2MHCConfig = field(default_factory=Magi2MHCConfig)
    moe_config: Magi2MoEConfig = field(default_factory=Magi2MoEConfig)

    def __post_init__(self) -> None:
        self.mm_layers = tuple(int(layer) for layer in self.mm_layers)
        if isinstance(self.mhc_config, Mapping):
            self.mhc_config = Magi2MHCConfig(**dict(self.mhc_config))
        if isinstance(self.moe_config, Mapping):
            self.moe_config = Magi2MoEConfig(**dict(self.moe_config))
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(
                f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Magi2ModelConfig:
        """Build from a ``configs/magi2.json`` ``arch_config`` mapping (or top-level config dict)."""
        raw = data.get("arch_config", data)
        if not isinstance(raw, Mapping):
            raise TypeError(f"Magi2ModelConfig expects a mapping, got {type(raw).__name__}")
        kwargs = dict(raw)
        if "mhc_config" in kwargs and isinstance(kwargs["mhc_config"], Mapping):
            kwargs["mhc_config"] = Magi2MHCConfig(**dict(kwargs["mhc_config"]))
        if "moe_config" in kwargs and isinstance(kwargs["moe_config"], Mapping):
            kwargs["moe_config"] = Magi2MoEConfig(**dict(kwargs["moe_config"]))
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """This rank's rows of one forward, sorted by modality (video, audio, text)."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    sizes: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """RMSNorm over the last dim; a multi-modality weight ``[E * dim]`` applies by ``sizes``."""
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class RMSNorm(nn.Module):
    """Per-modality or shared fp32-weighted RMSNorm matching MAGI-2 checkpoint weights."""

    def __init__(
        self,
        dim: int,
        num_modality: int = 1,
        out_dtype: torch.dtype | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """Bias-free linear with one weight per modality (``[E * out, in]``) over modality-sorted rows."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        assert sizes is not None, "sizes are required for multi-modality GroupedLinear"
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes), strict=True)):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU7 in fp32: ``gate * sigmoid(1.702 * gate) * (linear + 1)``."""
    gate = gate.float().clamp(max=7.0)
    linear = linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` on ``[gate | linear]`` concatenated along the last dimension."""
    gate, linear = x.chunk(2, dim=-1)
    return swiglu7_pair(gate, linear)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` ``[rows, heads, head_dim]`` by ``[sin | cos]``."""
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention with per-head sinks (FlashAttention -> ATen FA -> fp32 reference)
# ---------------------------------------------------------------------------


def _flash_attn_func():
    try:
        from flash_attn import flash_attn_func
    except (ImportError, OSError):
        return None
    return flash_attn_func


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    """Dense GQA over the first ``valid`` rows with per-head null-value softmax sinks.

    Args:
        q: ``[S, H, D]`` queries.
        k: ``[S, G, D]`` keys (``G`` divides ``H``).
        v: ``[S, G, D]`` values.
        sinks: ``[H]`` fp32 sink logits entering each row's softmax denominator with zero value.
        valid: Number of leading valid rows; trailing ``S - valid`` padding rows output zeros.
    """
    seq_len, num_heads_q, head_dim = q.shape
    num_heads_kv = k.shape[1]
    if valid <= 0:
        return q.new_zeros(seq_len, num_heads_q, head_dim)
    scale = head_dim**-0.5

    # 1. Exact upstream FlashAttention fast path (supports GQA natively).
    fa_func = _flash_attn_func()
    if fa_func is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        out, lse, _ = fa_func(
            q[None, :valid],
            k[None, :valid],
            v[None, :valid],
            softmax_scale=scale,
            return_attn_probs=True,
        )
        weight = torch.sigmoid(lse[0].T - sinks.float())
        out = out[0].float() * weight[..., None]
        if valid == seq_len:
            return out.to(q.dtype)
        return torch.cat([out.to(q.dtype), out.new_zeros(seq_len - valid, num_heads_q, head_dim, dtype=q.dtype)])

    # 2. PyTorch built-in FlashAttention on CUDA when flash_attn package is absent.
    if (
        q.is_cuda
        and torch.version.hip is None
        and q.dtype in (torch.bfloat16, torch.float16)
        and head_dim <= 256
        and head_dim % 8 == 0
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        kv_repeat = num_heads_q // num_heads_kv
        k_valid = k[:valid] if kv_repeat == 1 else k[:valid].repeat_interleave(kv_repeat, dim=1)
        v_valid = v[:valid] if kv_repeat == 1 else v[:valid].repeat_interleave(kv_repeat, dim=1)
        attended, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q[:valid].transpose(0, 1).unsqueeze(0),
            k_valid.transpose(0, 1).unsqueeze(0),
            v_valid.transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=scale,
        )
        weight = torch.sigmoid(lse[0].float() - sinks.float()[:, None])
        out = (attended[0].float() * weight[..., None]).transpose(0, 1).to(q.dtype)
        if valid == seq_len:
            return out
        return torch.cat([out, out.new_zeros(seq_len - valid, num_heads_q, head_dim)])

    # 3. Exact bounded-memory fp32 reference for CPU / unsupported GPUs.
    kv_repeat = num_heads_q // num_heads_kv
    k_valid = k[:valid] if kv_repeat == 1 else k[:valid].repeat_interleave(kv_repeat, dim=1)
    v_valid = v[:valid] if kv_repeat == 1 else v[:valid].repeat_interleave(kv_repeat, dim=1)
    ks = k_valid.float().transpose(0, 1)  # [H, valid, D]
    vs = v_valid.float().transpose(0, 1)  # [H, valid, D]
    sink_logits = sinks.float()
    out_valid = torch.empty((valid, num_heads_q, head_dim), device=q.device, dtype=torch.float32)
    query_chunk = max(1, min(valid, _REFERENCE_ATTN_MAX_SCORE_ELEMENTS // max(1, num_heads_q * valid)))
    for start in range(0, valid, query_chunk):
        stop = min(valid, start + query_chunk)
        qs = q[start:stop].float().transpose(0, 1)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
        sink_col = sink_logits.view(num_heads_q, 1, 1).expand(num_heads_q, stop - start, 1)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :valid]
        out_valid[start:stop] = torch.matmul(probs, vs).transpose(0, 1)
    out = out_valid.to(q.dtype)
    if valid == seq_len:
        return out
    return torch.cat([out, out.new_zeros(seq_len - valid, num_heads_q, head_dim)])


class Attention(nn.Module):
    """MAGI-2 grouped-query self-attention with per-head sigmoid output gate and sinks."""

    def __init__(self, config: Magi2ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, head_dim = config.hidden_size, config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = head_dim
        self.q_size = self.num_heads_q * head_dim
        self.kv_size = self.num_heads_kv * head_dim
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(head_dim, num_modality, out_dtype=torch.float32)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, num_q, num_kv, head_dim = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x.float(), ctx.sizes)
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        # Norms run in modality order; RoPE and attention run in sequence order.
        q = apply_rope(self.q_norm(q.reshape(rows, num_q, head_dim), ctx.sizes)[ctx.inv_perm], rope)
        k = apply_rope(self.k_norm(k.reshape(rows, num_kv, head_dim), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, num_kv, head_dim)[ctx.inv_perm]

        q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        out = parallel.head_to_seq(attention_with_sinks(q, k, v, sinks, ctx.valid))

        gate = torch.sigmoid(g).view(rows, num_q)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """Dense SwiGLU7 MLP used on non-MoE MAGI-2 layers."""

    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(x, ctx.sizes)).to(x.dtype), ctx.sizes)


class _MoERouter(nn.Module):
    """Router parameter holder preserving ``router.weight`` and ``router.expert_bias`` keys."""

    expert_bias: torch.Tensor

    def __init__(self, total_experts: int, d_head: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(total_experts, d_head, dtype=torch.float32))
        self.register_buffer("expert_bias", torch.zeros(total_experts, dtype=torch.float32))


class MultiHeadMoE(nn.Module):
    """Multi-head sigmoid-routed MoE with expert parallelism across heads.

    The hidden state ``[rows, hidden]`` is split into ``num_heads`` heads of
    ``d_head`` features; each head routes to ``top_k`` of its own ``num_experts``
    experts. Heads are padded to a multiple of ``world_size`` and split across
    ranks; ``router`` stores all heads while ``W_gate_up`` and ``W_down`` hold
    only this rank's local heads.
    """

    def __init__(
        self,
        hidden: int,
        config: Magi2MoEConfig,
        *,
        world_size_override: int | None = None,
        rank_override: int | None = None,
    ) -> None:
        super().__init__()
        ws = parallel.world_size() if world_size_override is None else int(world_size_override)
        r = parallel.rank() if rank_override is None else int(rank_override)
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.route_scale = config.route_scale
        self.d_head = hidden // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        num_e = self.num_experts
        local_e = self.local_heads * self.num_experts
        d, f = self.d_head, self.d_expert
        self.router = _MoERouter(self.padded_heads * num_e, d)
        # Per expert: gate rows [0:f], then up rows [f:2*f].
        self.W_gate_up = nn.Parameter(torch.empty(local_e, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(local_e, d, f, dtype=torch.bfloat16))

    def _expert_weights(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(gate [d, f], up [d, f], down [f, d])`` of local expert ``index``."""
        f = self.d_expert
        return self.W_gate_up[index, :f].t(), self.W_gate_up[index, f:].t(), self.W_down[index].t()

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``x [S, lH, d]`` -> ``(probs [lH, S, top_k], ids [lH, S, top_k])``."""
        local_h, num_e = self.local_heads, self.num_experts
        rows = slice(self.head_start * num_e, (self.head_start + local_h) * num_e)
        gate = self.router.weight[rows].view(local_h, num_e, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(local_h, 1, num_e)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Compute the weighted sum of every token's routed SwiGLU7 experts."""
        seq_len, local_h, d_head = x.shape
        out = torch.zeros(seq_len, local_h, d_head, dtype=torch.float32, device=x.device)
        for h in range(local_h):
            if self.head_start + h >= self.num_heads:
                continue
            flat = ids[h].flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // self.top_k
            weights = probs[h].flatten()[order]
            inputs = x[:, h].index_select(0, tokens)
            outputs = torch.empty_like(inputs)
            start = 0
            for e, count in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
                if count:
                    w_gate, w_up, w_down = self._expert_weights(h * self.num_experts + e)
                    rows = inputs[start : start + count].to(w_gate.dtype)
                    hidden = swiglu7_pair(rows @ w_gate, rows @ w_up).to(w_down.dtype)
                    outputs[start : start + count] = (hidden @ w_down).to(inputs.dtype)
                    start += count
            out[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        heads = parallel.seq_to_head(heads)
        out = self._experts(heads, *self._route(heads))
        out = parallel.head_to_seq(out)
        return out[:, : self.num_heads].reshape(s, -1)


class MoELayer(nn.Module):
    """Routed multi-head MoE (between ``split_linear`` and ``merge_linear``) plus shared and per-modality MLPs."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes)).to(x.dtype)
        return routed + (shared + self.modality_down_proj(specific, ctx.sizes))


# ---------------------------------------------------------------------------
# Hyper-connections and Transformer layer
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection (mHC) wrapping one transformer branch."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix streams ``s [T, n, c]`` -> ``(h_post [T, n], h_res [T, n, n], branch_in [T, c])``."""
        num_tokens, n = s.shape[0], self.n
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(num_tokens, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    """Attention and MLP (dense or MoE), each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: Magi2ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe_config.moe_layers:
            self.mlp: nn.Module = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters and RoPE
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """``[sin | cos]`` RoPE features for 3-axis ``[L, 9]`` or 4-axis multimodal ``[L, 10]`` coords."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.multimodal = multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw = coords[:, first : first + 3]
        sizes = coords[:, first + 3 : first + 6]
        refs = coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds every row by modality into the ``num_stream * hidden`` residual stream."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        # Matches upstream MAGI-2: 6144 // 64 = 96 rotary dims out of head_dim=128.
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """Embed ``x [L, C]`` video/audio rows and ``text [n, text_in_channels]`` text rows."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        text_rows = (modality == TEXT).nonzero().flatten()
        if text_rows.numel():
            out[text_rows] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            if rows.numel():
                out[rows] = linear(x[rows, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """Project RMS-normalized video and audio rows to velocity outputs; other rows output zeros."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            if rows.numel():
                y = F.linear(rms_norm(x[rows], None, [], 1e-6, torch.float32), linear.weight.float())
                out[rows, : linear.out_features] = y
        return out


# ---------------------------------------------------------------------------
# Top-level Transformer
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])
        self.layer_offload_device: torch.device | None = None
        self._offload_cpu_cache: dict[
            int, tuple[list[tuple[nn.Parameter, torch.Tensor]], list[tuple[nn.Module, str, torch.Tensor]]]
        ] = {}
        self._pin_disabled = False

    def _get_offload_cpu_entries(
        self,
        layer_idx: int,
        layer: nn.Module,
        offload: torch.device,
    ) -> tuple[list[tuple[nn.Parameter, torch.Tensor]], list[tuple[nn.Module, str, torch.Tensor]]]:
        cached = self._offload_cpu_cache.get(layer_idx)
        if cached is not None:
            param_entries, buf_entries = cached
            if all(param.data is cpu_t for param, cpu_t in param_entries) and all(
                mod._buffers.get(name) is cpu_b for mod, name, cpu_b in buf_entries
            ):
                return cached

        cpu_by_src: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def _to_pinned_cpu(tensor: torch.Tensor) -> torch.Tensor:
            src_id = id(tensor)
            existing = cpu_by_src.get(src_id)
            if existing is not None:
                return existing[1]
            cpu_t = tensor if tensor.device.type == "cpu" else tensor.to("cpu")
            if offload.type == "cuda" and not self._pin_disabled and not cpu_t.is_pinned():
                try:
                    cpu_t = cpu_t.pin_memory()
                except RuntimeError:
                    self._pin_disabled = True
            cpu_by_src[src_id] = (tensor, cpu_t)
            return cpu_t

        param_entries: list[tuple[nn.Parameter, torch.Tensor]] = []
        for param in layer.parameters():
            cpu_t = _to_pinned_cpu(param.data)
            param.data = cpu_t
            param_entries.append((param, cpu_t))

        buf_entries: list[tuple[nn.Module, str, torch.Tensor]] = []
        for mod in layer.modules():
            for name, buf in mod._buffers.items():
                if buf is None:
                    continue
                cpu_b = _to_pinned_cpu(buf)
                mod._buffers[name] = cpu_b
                buf_entries.append((mod, name, cpu_b))

        entries = (param_entries, buf_entries)
        self._offload_cpu_cache[layer_idx] = entries
        return entries

    def run_layers(self, hidden: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        offload = self.layer_offload_device
        if offload is None:
            for layer in self.layers:
                hidden = layer(hidden, rope, ctx)
            return hidden

        for layer_idx, layer in enumerate(self.layers):
            param_entries, buf_entries = self._get_offload_cpu_entries(layer_idx, layer, offload)
            try:
                for param, cpu_t in param_entries:
                    param.data = cpu_t.to(offload, non_blocking=True)
                for mod, name, cpu_b in buf_entries:
                    mod._buffers[name] = cpu_b.to(offload, non_blocking=True)
                hidden = layer(hidden, rope, ctx)
            finally:
                for param, cpu_t in param_entries:
                    param.data = cpu_t
                for mod, name, cpu_b in buf_entries:
                    mod._buffers[name] = cpu_b
        return hidden


class Magi2Transformer(nn.Module):
    """Full MAGI-2 joint audio-video-text diffusion transformer."""

    def __init__(self, config: Magi2ModelConfig | None = None) -> None:
        super().__init__()
        config = config or Magi2ModelConfig()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Run one denoising forward on the full sequence (replicated across ranks).

        Args:
            x: ``[L, 64]`` fp32 video/audio latent rows (zeros elsewhere).
            text: ``[n, text_in_channels]`` features of the ``n`` TEXT rows in row order.
            coords: ``[L, 9]`` or ``[L, 10]`` coordinates.
            modality: ``[L]`` integer modality tags (``VIDEO=0, AUDIO=1, TEXT=2``).
            time_features: ``[L, time_channel_dim]`` sinusoidal diffusion-time features.
            valid: Leading number of real tokens before padding.

        Returns:
            ``[L, 64]`` fp32 velocity tensor (video rows populate the first ``video_in_channels``).
        """
        start, end = parallel.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x, coords, modality, time_features = (t[start:end] for t in (x, coords, modality, time_features))
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.perm]
        hidden = self.block.run_layers(hidden, rope, ctx)
        hidden = hidden[ctx.inv_perm]
        return parallel.gather_rows(self.post_adapter(hidden, modality))

    def reset_buffers(self) -> None:
        """Recompute non-persistent buffers after building on the meta device."""
        self.pre_adapter.rope.reset_buffers()


__all__ = [
    "AUDIO",
    "MLP",
    "NUM_MODALITY",
    "TEXT",
    "VIDEO",
    "Attention",
    "ForwardContext",
    "FourierRope",
    "GroupedLinear",
    "HyperConnection",
    "Magi2MHCConfig",
    "Magi2MoEConfig",
    "Magi2ModelConfig",
    "Magi2Transformer",
    "MoELayer",
    "MultiHeadMoE",
    "PostAdapter",
    "PreAdapter",
    "RMSNorm",
    "TransformerLayer",
    "apply_rope",
    "attention_with_sinks",
    "rms_norm",
    "swiglu7",
    "swiglu7_pair",
]

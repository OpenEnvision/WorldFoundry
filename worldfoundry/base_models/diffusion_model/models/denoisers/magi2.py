# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/infra/checkpoint.py
# and denoising seam from inference/pipeline/pipeline.py), released under the
# MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: adapted to WorldFoundry's joint-multimodal Denoiser
# contract with EP head-sliced safetensors loading and per-request sequence caching.

"""MAGI-2 (482B MoE) checkpoint loader and joint multimodal denoiser adapter."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from ...components import ComponentBuildContext
from ...contracts import MultiModalDenoiserInput, MultiModalDenoiserOutput
from ...loaders import NativeCheckpointResolver
from ...optimizations import OffloadMode
from ..networks.magi2.magi2_dit import Magi2ModelConfig, Magi2Transformer, MultiHeadMoE
from ..representations.magi2.sequence import Magi2DataProxyConfig, Magi2References, Magi2Sequence

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")


def _checkpoint_index(ckpt_dir: str | Path) -> dict[str, str]:
    """Map every tensor name to its safetensors shard path (index JSON or direct shards)."""
    root = Path(ckpt_dir).expanduser()
    if root.is_file():
        with safe_open(str(root), framework="pt") as handle:
            return {name: str(root) for name in handle.keys()}  # noqa: SIM118
    index_path = root / INDEX_FILE
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return {name: os.path.join(str(root), shard) for name, shard in weight_map.items()}
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no {INDEX_FILE} or *.safetensors shards under {root}")
    mapping: dict[str, str] = {}
    for shard in shards:
        if shard.name == "audio_latent_stats.safetensors":
            continue
        with safe_open(str(shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                mapping[name] = str(shard)
    return mapping


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    """Return the owning :class:`MultiHeadMoE` submodule and local parameter name, if any."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    submodule = model.get_submodule(prefix + ".moe_mlp")
    if not isinstance(submodule, MultiHeadMoE):
        return None
    return submodule, local


def _read_tensor(handle: Any, model: Magi2Transformer, name: str, target: Tensor) -> Tensor:
    """Read a full tensor or this rank's EP head slice (zero-padded for padded heads)."""
    owner = _moe_owner(model, name)
    if owner is None or not (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
        return handle.get_tensor(name)
    moe, local = owner
    num_e = moe.num_experts
    if local in _ROUTER_ROWS:
        first, last = 0, moe.num_heads
    else:
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    rows = handle.get_slice(name)[first * num_e : max(first, last) * num_e]
    if rows.shape[0] < target.shape[0]:
        rows = torch.cat([rows, rows.new_zeros(target.shape[0] - rows.shape[0], *rows.shape[1:])])
    return rows


@torch.no_grad()
def load_magi2_transformer(
    config: Magi2ModelConfig,
    ckpt_dir: str | Path,
    device: torch.device | str = "cuda",
    *,
    layer_offload_device: torch.device | str | None = None,
) -> Magi2Transformer:
    """Build :class:`Magi2Transformer` and load every parameter/buffer strictly from ``ckpt_dir``.

    MoE expert tensors (``W_gate_up``, ``W_down``) are read only for this rank's
    expert-parallel heads, matching ``sand-ai/MAGI-2`` sharded checkpoints.
    """
    target_device = torch.device("cpu") if layer_offload_device is not None else torch.device(device)
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.to_empty(device=target_device)
    model.reset_buffers()

    index = _checkpoint_index(ckpt_dir)
    targets = model.state_dict()
    missing = sorted(set(targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")

    by_file: dict[str, list[str]] = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)

    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as handle:
            for name in names:
                target = targets[name]
                tensor = _read_tensor(handle, model, name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, "
                        f"model {tuple(target.shape)} {target.dtype}"
                    )
                target.copy_(tensor)

    if layer_offload_device is not None:
        exec_device = torch.device(layer_offload_device)
        model.pre_adapter.to(exec_device)
        model.post_adapter.to(exec_device)
        model.block.layer_offload_device = exec_device
    return model.eval()


class Magi2Denoiser:
    """Adapter exposing :class:`Magi2Transformer` through the ``joint-multimodal`` contract.

    Caches the packed :class:`Magi2Sequence` per ``request_id`` across denoising steps
    and releases it in :meth:`end_request`.
    """

    def __init__(
        self,
        model: Magi2Transformer,
        *,
        data_proxy_config: Magi2DataProxyConfig | None = None,
        vae_stride: tuple[int, int, int] = (4, 16, 16),
    ) -> None:
        self.model = model
        self.data_proxy_config = data_proxy_config or Magi2DataProxyConfig()
        self.vae_stride = (int(vae_stride[0]), int(vae_stride[1]), int(vae_stride[2]))
        self._sequence_cache: dict[str, Magi2Sequence] = {}

    def end_request(self, request_id: str, *, error: BaseException | None = None) -> None:
        """Drop any cached :class:`Magi2Sequence` when a denoising run finishes or fails."""
        del error
        self._sequence_cache.pop(request_id, None)

    @staticmethod
    def _scalar_timestep(value: Any) -> float:
        if isinstance(value, Tensor):
            return float(value.detach().reshape(-1)[0].item())
        return float(value)

    @staticmethod
    def _has_frozen_first_frame(video_state: Any, conditioning: Mapping[str, object]) -> bool:
        if bool(conditioning.get("has_first_frame", False)):
            return True
        mask = video_state.denoise_mask
        return bool(mask.numel() > 0 and float(mask.reshape(-1)[0].item()) == 0.0)

    def _get_or_build_sequence(
        self,
        *,
        request_id: str | None,
        grid: tuple[int, int, int],
        fps: float,
        stride: int,
        audio_len: int,
        text: Tensor,
        refs: Magi2References,
        device: torch.device,
    ) -> Magi2Sequence:
        if request_id is not None and request_id in self._sequence_cache:
            return self._sequence_cache[request_id]
        seq = Magi2Sequence(
            self.data_proxy_config,
            grid=grid,
            fps=fps,
            stride=stride,
            audio_len=audio_len,
            text=text.to(device),
            refs=refs.to(device),
            device=device,
        )
        if request_id is not None:
            self._sequence_cache[request_id] = seq
        return seq

    @torch.no_grad()
    def __call__(self, model_input: MultiModalDenoiserInput) -> MultiModalDenoiserOutput:
        if not isinstance(model_input, MultiModalDenoiserInput):
            raise TypeError(f"Magi2Denoiser requires MultiModalDenoiserInput, got {type(model_input).__name__}")

        video_state = model_input.modalities["video"]
        audio_state = model_input.modalities["audio"]
        video_latent = video_state.latent  # [1, 48, T, H, W]
        audio_latent = audio_state.latent  # [1, A, 64]
        if video_latent.shape[0] != 1 or audio_latent.shape[0] != 1:
            raise ValueError("Magi2Denoiser supports batch_size=1 per request")

        device = video_latent.device
        conditioning = model_input.conditioning
        modality_timesteps = conditioning.get("modality_timesteps")
        if not isinstance(modality_timesteps, Mapping):
            raise KeyError("Magi2Denoiser requires conditioning['modality_timesteps']")

        video_sigma = self._scalar_timestep(modality_timesteps["video"])
        audio_sigma = self._scalar_timestep(modality_timesteps["audio"])

        text = conditioning.get("text")
        if not isinstance(text, Tensor):
            raise TypeError("Magi2Denoiser requires tensor conditioning['text']")
        if text.ndim == 3:
            if text.shape[0] != 1:
                raise ValueError(f"Magi2Denoiser expects batch_size=1 text tensor, got shape {tuple(text.shape)}")
            text = text[0]

        raw_refs = conditioning.get("references")
        refs = raw_refs if isinstance(raw_refs, Magi2References) else Magi2References()

        raw_fps = conditioning.get("fps", 25.0)
        fps = float(raw_fps) if isinstance(raw_fps, (int, float)) else 25.0
        stride_opt: Any = conditioning.get("vae_stride", self.vae_stride)
        temporal_stride = int(stride_opt[0]) if isinstance(stride_opt, (tuple, list)) else int(stride_opt)
        raw_req_id = conditioning.get("request_id")
        request_id = str(raw_req_id) if isinstance(raw_req_id, str) and raw_req_id else None

        video = video_latent[0]  # [C, T, H, W]
        audio = audio_latent[0]  # [A, 64]
        grid = (int(video.shape[1]), int(video.shape[2]), int(video.shape[3]))
        seq = self._get_or_build_sequence(
            request_id=request_id,
            grid=grid,
            fps=fps,
            stride=temporal_stride,
            audio_len=int(audio.shape[0]),
            text=text,
            refs=refs,
            device=device,
        )

        video_t = torch.full((grid[0],), video_sigma, device=device, dtype=torch.float32)
        if self._has_frozen_first_frame(video_state, conditioning):
            video_t[0] = 0.0

        video_v, audio_v = seq.forward(self.model, video, video_t, audio, audio_t=audio_sigma)
        return MultiModalDenoiserOutput(
            samples={
                "video": video_v.unsqueeze(0),
                "audio": audio_v.unsqueeze(0),
            }
        )


def build_magi2_denoiser(context: ComponentBuildContext) -> Magi2Denoiser:
    """Load the MAGI-2 DiT checkpoint and wrap it in :class:`Magi2Denoiser`."""
    options = context.component_options
    materialized = NativeCheckpointResolver().materialize(context.require_checkpoint("weights"))
    ckpt_source = materialized.root if materialized.root.is_dir() else materialized.paths[0]

    raw_model_config = options.get("model_config")
    if isinstance(raw_model_config, Magi2ModelConfig):
        config = raw_model_config
    elif isinstance(raw_model_config, Mapping):
        config = Magi2ModelConfig.from_dict(raw_model_config)
    elif ckpt_source.is_dir() and (ckpt_source / "config.json").is_file():
        config = Magi2ModelConfig.from_dict(json.loads((ckpt_source / "config.json").read_text(encoding="utf-8")))
    else:
        config = Magi2ModelConfig()

    use_layer_offload = bool(options.get("layer_offload", context.policy.offload.mode is not OffloadMode.NONE))
    model = load_magi2_transformer(
        config,
        ckpt_source,
        device=context.policy.device,
        layer_offload_device=context.policy.device if use_layer_offload else None,
    )

    raw_proxy = options.get("data_proxy_config")
    if isinstance(raw_proxy, Magi2DataProxyConfig):
        proxy_cfg = raw_proxy
    elif isinstance(raw_proxy, Mapping):
        proxy_cfg = Magi2DataProxyConfig(**dict(raw_proxy))
    else:
        proxy_cfg = Magi2DataProxyConfig()

    raw_stride: Any = options.get("vae_stride", (4, 16, 16))
    vae_stride = (int(raw_stride[0]), int(raw_stride[1]), int(raw_stride[2]))
    return Magi2Denoiser(model, data_proxy_config=proxy_cfg, vae_stride=vae_stride)


__all__ = [
    "INDEX_FILE",
    "Magi2Denoiser",
    "build_magi2_denoiser",
    "load_magi2_transformer",
]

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

"""Native joint video-audio denoiser adapter for SANA-Video 2.5."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ...components import ComponentBuildContext
from ...contracts import MultiModalDenoiserInput, MultiModalDenoiserOutput
from ...loaders import ModuleLoadSpec, NativeModuleLoader
from ...optimizations import AttentionBackend
from ..networks.sana.normalization import RMSNorm
from ..networks.sana.sana_video2 import DepthRMSNorm
from ..networks.sana.sana_video25 import SanaVideo25Model, SanaVideo25Module, add_lora, merge_lora

_DEFAULT_SANA_VIDEO25_CONFIG: dict[str, object] = {
    "depth": 40,
    "hidden_size": 4096,
    "num_heads": 32,
    "patch_size": (1, 1, 1),
    "in_channels": 128,
    "caption_channels": 4096,
    "text_channels": 15360,
    "text_group_channels": 2560,
    "linear_head_dim": 128,
    "softmax_head_dim": 256,
    "attn_res_block_size": 8,
    "softmax_ratio": 0.25,
    "audio_latent_channels": 64,
    "audio_hidden_size": 1408,
    "audio_num_heads": 22,
    "audio_mlp_ratio": 4.0,
    "rope_theta": 10000.0,
    "rope_time_scale": 40.0,
    "tokens_per_second": 40.0,
    "temporal_stride": 8,
}


def sana_video25_config(
    *,
    fewstep: bool = False,
    use_xformers: bool | None = None,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return the checkpoint-compatible SANA-Video 2.5 module constructor config."""

    config = dict(_DEFAULT_SANA_VIDEO25_CONFIG)
    if overrides:
        for key, value in overrides.items():
            if key in config:
                config[key] = value
    config["fewstep"] = bool(fewstep)
    if use_xformers is not None:
        config["use_xformers"] = bool(use_xformers)
    return config


def convert_sana_video25_state_dict(state_dict: Mapping[str, object]) -> Mapping[str, object]:
    """Normalize SANA-Video 2.5 checkpoint keys onto :class:`SanaVideo25Module`."""

    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], Mapping):
        state_dict = state_dict["state_dict"]
    converted: dict[str, object] = {}
    for raw_key, value in state_dict.items():
        key = str(raw_key)
        if key.startswith("module."):
            key = key.removeprefix("module.")
        if key.startswith("model."):
            key = key.removeprefix("model.")
        converted[key] = value
    return converted


def _sana_video25_vram_module_map() -> Mapping[type[nn.Module], type[nn.Module]]:
    from worldfoundry.core.vram import AutoWrappedLinear, AutoWrappedModule

    module_map: dict[type[nn.Module], type[nn.Module]] = {
        nn.Linear: AutoWrappedLinear,
        nn.Conv3d: AutoWrappedModule,
        nn.LayerNorm: AutoWrappedModule,
        RMSNorm: AutoWrappedModule,
        DepthRMSNorm: AutoWrappedModule,
    }
    if hasattr(nn, "RMSNorm"):
        module_map[nn.RMSNorm] = AutoWrappedModule
    return module_map


def _prepare_execution_tensors(
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Place unwrapped direct tensors without materializing offloaded descendants."""

    from worldfoundry.core.vram import AutoTorchModule, move_direct_tensors_to_device

    layerwise_offload = hasattr(model, "_worldfoundry_layerwise_cpu_offload_handle")

    def visit(module: nn.Module) -> None:
        module._worldfoundry_execution_dtype = dtype
        if isinstance(module, AutoTorchModule):
            return
        if not layerwise_offload and not getattr(module, "_worldfoundry_layerwise_cpu_offload", False):
            move_direct_tensors_to_device(module, device=device, dtype=dtype)
        for child in module.children():
            visit(child)

    visit(model)


def _merge_sana_video25_lora(model: nn.Module, lora_path: str | Path) -> None:
    """Load a SANA-Video 2.5 safetensors LoRA checkpoint and merge it into ``model``."""

    from safetensors import safe_open

    path = Path(lora_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SANA-Video 2.5 LoRA checkpoint does not exist: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "rank" not in metadata or "alpha" not in metadata:
            raise ValueError(f"SANA-Video 2.5 LoRA metadata must define 'rank' and 'alpha': {path}")
        rank = int(metadata["rank"])
        alpha = float(metadata["alpha"])
        lora_state = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118
    if not isinstance(model, SanaVideo25Model):
        raise TypeError(f"expected SanaVideo25Model for LoRA merge, got {type(model).__name__}")
    add_lora(model, rank=rank, alpha=alpha)
    result = model.load_state_dict(lora_state, strict=False)
    missing = [key for key in result.missing_keys if ".lora_" in key]
    if missing or result.unexpected_keys:
        raise ValueError(
            "SANA-Video 2.5 LoRA weights do not match model: "
            f"missing={missing[:5]}, unexpected={list(result.unexpected_keys)[:5]}"
        )
    merge_lora(model)


class SanaVideo25Denoiser:
    """Adapter exposing :class:`SanaVideo25Model` through the joint multimodal contract."""

    def __init__(
        self,
        model: SanaVideo25Model,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model
        self.compute_dtype = compute_dtype

    @staticmethod
    def _batch_tensor(value: Any, *, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if isinstance(value, Tensor):
            tensor = value.to(device=device, dtype=dtype)
        else:
            tensor = torch.tensor(float(value), device=device, dtype=dtype)
        if tensor.ndim == 0:
            return tensor.expand(batch)
        if tensor.shape[0] == 1 and batch > 1:
            return tensor.expand(batch)
        return tensor

    def __call__(self, model_input: MultiModalDenoiserInput) -> MultiModalDenoiserOutput:
        if not isinstance(model_input, MultiModalDenoiserInput):
            raise TypeError(f"SanaVideo25Denoiser requires MultiModalDenoiserInput, got {type(model_input).__name__}")
        video = model_input.modalities["video"].latent
        audio = model_input.modalities["audio"].latent
        batch = video.shape[0]
        device = video.device

        conditioning = model_input.conditioning
        modality_timesteps = conditioning.get("modality_timesteps")
        if not isinstance(modality_timesteps, Mapping):
            raise KeyError("SanaVideo25Denoiser requires conditioning['modality_timesteps']")
        video_sigma = self._batch_tensor(modality_timesteps["video"], batch=batch, device=device, dtype=torch.float32)
        audio_sigma = self._batch_tensor(modality_timesteps["audio"], batch=batch, device=device, dtype=torch.float32)

        target_timesteps = conditioning.get("target_timesteps")
        target_video_sigma: Tensor | None = None
        target_audio_sigma: Tensor | None = None
        if isinstance(target_timesteps, Mapping):
            if "video" in target_timesteps:
                target_video_sigma = self._batch_tensor(
                    target_timesteps["video"],
                    batch=batch,
                    device=device,
                    dtype=torch.float32,
                )
            if "audio" in target_timesteps:
                target_audio_sigma = self._batch_tensor(
                    target_timesteps["audio"],
                    batch=batch,
                    device=device,
                    dtype=torch.float32,
                )

        text = conditioning["text"]
        text_mask = conditioning["text_mask"]
        if not isinstance(text, Tensor) or not isinstance(text_mask, Tensor):
            raise TypeError("SanaVideo25Denoiser requires tensor conditioning['text'] and conditioning['text_mask']")
        text = text.to(device=device)
        text_mask = text_mask.to(device=device)
        if text.shape[0] == 1 and batch > 1:
            text = text.expand(batch, -1, -1)
        if text_mask.shape[0] == 1 and batch > 1:
            text_mask = text_mask.expand(batch, -1)

        fps = self._batch_tensor(conditioning.get("fps", 24.0), batch=batch, device=device, dtype=torch.float32)

        use_autocast = device.type == "cuda" and self.compute_dtype in {torch.bfloat16, torch.float16}
        if use_autocast:
            with torch.autocast(device_type="cuda", dtype=self.compute_dtype):
                video_pred, audio_pred = self.model(
                    video,
                    audio,
                    video_sigma,
                    audio_sigma,
                    text,
                    text_mask,
                    fps,
                    target_video_sigma=target_video_sigma,
                    target_audio_sigma=target_audio_sigma,
                )
        else:
            video_pred, audio_pred = self.model(
                video,
                audio,
                video_sigma,
                audio_sigma,
                text,
                text_mask,
                fps,
                target_video_sigma=target_video_sigma,
                target_audio_sigma=target_audio_sigma,
            )

        return MultiModalDenoiserOutput(samples={"video": video_pred, "audio": audio_pred})


def build_sana_video25_denoiser(context: ComponentBuildContext) -> SanaVideo25Denoiser:
    """Load the SANA-Video 2.5 base or few-step DiT checkpoint via :class:`NativeModuleLoader`."""

    options = context.component_options
    fewstep = bool(options.get("fewstep", False))
    explicit_xformers = options.get("use_xformers")
    if explicit_xformers is not None:
        use_xformers: bool | None = bool(explicit_xformers)
    elif context.policy.device.type == "cpu" or context.policy.attention is AttentionBackend.SDPA:
        use_xformers = False
    else:
        use_xformers = None

    raw_model_config = options.get("model_config")
    overrides = raw_model_config if isinstance(raw_model_config, Mapping) else None
    config = sana_video25_config(fewstep=fewstep, use_xformers=use_xformers, overrides=overrides)

    lora_path = options.get("lora_path")
    post_load_hook = None
    if lora_path is not None:
        if not isinstance(lora_path, (str, Path)) or not str(lora_path).strip():
            raise ValueError("lora_path must be a non-empty filesystem path")
        resolved_lora = Path(lora_path).expanduser()

        def _post_load(module: nn.Module) -> None:
            _merge_sana_video25_lora(module, resolved_lora)

        post_load_hook = _post_load

    model = NativeModuleLoader().load(
        ModuleLoadSpec(
            module_class=SanaVideo25Module,
            config=config,
            state_dict_converter=convert_sana_video25_state_dict,
            vram_module_map=_sana_video25_vram_module_map(),
            layer_container="video.blocks",
            post_load_hook=post_load_hook,
        ),
        context.require_checkpoint("weights"),
        context.policy,
    )
    if not isinstance(model, SanaVideo25Model):
        raise TypeError(f"expected SanaVideo25Model, got {type(model).__name__}")
    _prepare_execution_tensors(
        model,
        device=context.policy.device,
        dtype=context.policy.dtype,
    )
    model.eval()
    return SanaVideo25Denoiser(model, compute_dtype=context.policy.dtype)


__all__ = [
    "SanaVideo25Denoiser",
    "build_sana_video25_denoiser",
    "convert_sana_video25_state_dict",
    "sana_video25_config",
]

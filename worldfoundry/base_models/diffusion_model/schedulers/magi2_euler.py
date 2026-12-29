# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/pipeline/pipeline.py),
# released under the MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: adapted to WorldFoundry's DiffusionScheduler and
# MultiModalScheduler protocols.

"""Guidance-free shifted-schedule Euler flow scheduler for MAGI-2.

Uses independent time-shifted linear grids for video (default ``shift=7.0``) and
audio (default ``audio_shift=3.0``) and updates each modality via deterministic
Euler steps ``x <- x - v(x, t) * (t - t_next)`` without classifier-free guidance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import Tensor

from ..components import ComponentBuildContext
from ..contracts import ModalityState, SamplingConfig, SchedulerStep
from ..runners.joint_multimodal import MultiModalSchedulerStep


def _validate_positive_shift(value: object, name: str) -> float:
    parsed = float(cast(Any, value))
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return parsed


def shift_magi2_timestep(t: Tensor, shift: float) -> Tensor:
    """Apply MAGI-2 flow time shift ``shift * t / (1 + (shift - 1) * t)``."""
    return shift * t / (1.0 + (shift - 1.0) * t)


class Magi2FlowEulerScheduler:
    """Dual-clock guidance-free Euler flow scheduler for MAGI-2 (16 steps default)."""

    def __init__(
        self,
        *,
        video_shift: float = 7.0,
        audio_shift: float = 3.0,
    ) -> None:
        self.video_shift = _validate_positive_shift(video_shift, "video_shift")
        self.audio_shift = _validate_positive_shift(audio_shift, "audio_shift")

    def schedule(
        self,
        sampling: SamplingConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[SchedulerStep]:
        del dtype
        shift = _validate_positive_shift(
            sampling.scheduler_options.get("shift", sampling.scheduler_options.get("video_shift", self.video_shift)),
            "shift",
        )
        grid = torch.linspace(1.0, 0.0, sampling.num_inference_steps + 1, dtype=torch.float32)
        ts = shift_magi2_timestep(grid, shift).to(device)
        return tuple(
            SchedulerStep(index=i, timestep=ts[i], next_timestep=ts[i + 1]) for i in range(sampling.num_inference_steps)
        )

    def scale_model_input(self, latents: Tensor, step: SchedulerStep) -> Tensor:
        del step
        return latents

    def step(
        self,
        model_output: Tensor,
        step: SchedulerStep,
        latents: Tensor,
        *,
        generator: torch.Generator,
    ) -> Tensor:
        del generator
        dt = (step.timestep - step.next_timestep).to(device=latents.device, dtype=torch.float32)
        return latents.float() - model_output.float() * dt

    def schedule_modalities(
        self,
        sampling: SamplingConfig,
        states: Mapping[str, ModalityState],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[MultiModalSchedulerStep]:
        del states, dtype
        options = sampling.scheduler_options
        video_shift = _validate_positive_shift(
            options.get("shift", options.get("video_shift", self.video_shift)),
            "shift",
        )
        audio_shift = _validate_positive_shift(
            options.get("audio_shift", self.audio_shift),
            "audio_shift",
        )
        steps = sampling.num_inference_steps
        base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
        video_ts = shift_magi2_timestep(base, video_shift).to(device)
        audio_ts = shift_magi2_timestep(base, audio_shift).to(device)

        return tuple(
            MultiModalSchedulerStep(
                index=i,
                total_steps=steps,
                timesteps={"video": video_ts[i], "audio": audio_ts[i]},
                next_timesteps={"video": video_ts[i + 1], "audio": audio_ts[i + 1]},
                guidance_scales={"video": 1.0, "audio": 1.0},
                guidance_rescales={"video": 0.0, "audio": 0.0},
            )
            for i in range(steps)
        )

    def scale_modality_input(
        self,
        modality: str,
        latents: Tensor,
        step: MultiModalSchedulerStep,
    ) -> Tensor:
        del modality, step
        return latents

    def step_modality(
        self,
        modality: str,
        model_output: Tensor,
        step: MultiModalSchedulerStep,
        latents: Tensor,
        *,
        generator: torch.Generator,
    ) -> Tensor:
        del generator
        dt = (step.timesteps[modality] - step.next_timesteps[modality]).to(
            device=latents.device,
            dtype=torch.float32,
        )
        return latents.float() - model_output.float() * dt


def build_magi2_euler_scheduler(context: ComponentBuildContext) -> Magi2FlowEulerScheduler:
    """Build the MAGI-2 guidance-free shifted Euler flow scheduler."""
    options = context.component_options
    return Magi2FlowEulerScheduler(
        video_shift=_validate_positive_shift(options.get("shift", options.get("video_shift", 7.0)), "video_shift"),
        audio_shift=_validate_positive_shift(options.get("audio_shift", 3.0), "audio_shift"),
    )


__all__ = [
    "Magi2FlowEulerScheduler",
    "build_magi2_euler_scheduler",
    "shift_magi2_timestep",
]

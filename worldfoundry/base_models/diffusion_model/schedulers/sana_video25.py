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

"""Joint video-audio schedulers for SANA-Video 2.5.

Adapted from NVlabs/Sana ``diffusion/scheduler/sana_video25_sampler.py``
(commit ``f348d414272a80c3786f8236a7e7098d69dfe404``).

Flow convention: ``x_sigma = (1 - sigma) * x0 + sigma * noise`` and the denoiser
predicts velocity ``noise - x0``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from ..components import ComponentBuildContext
from ..contracts import ModalityState, SamplingConfig, SchedulerStep
from ..runners.joint_multimodal import MultiModalSchedulerStep

# Distilled video noise levels of the few-step SANA-Video 2.5 checkpoint:
# sigma_k = shift_6(0.999 * (1 - k / steps)); the 4-step grid is every other
# point of the 8-step grid.
FEWSTEP_VIDEO_SIGMAS: Mapping[int, tuple[float, ...]] = {
    8: (
        0.9998332262,
        0.9765623182,
        0.9471688271,
        0.9088703563,
        0.8568977118,
        0.7823363063,
        0.6663702130,
        0.4612543286,
    ),
    4: (
        0.9998332262,
        0.9471688271,
        0.8568977118,
        0.6663702130,
    ),
}


def shift_sigma(sigma: Tensor, shift: float) -> Tensor:
    """Apply flow time-shift while pinning ``sigma == 1`` exactly to ``1``."""

    return torch.where(sigma == 1, torch.ones_like(sigma), shift * sigma / (1.0 + (shift - 1.0) * sigma))


def rescale_cfg(cond: Tensor, guided: Tensor, phi: float) -> Tensor:
    """Standard-deviation CFG rescaling matching SANA-Video 2.5."""

    dims = tuple(range(1, cond.ndim))
    ratio = cond.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return phi * (guided * ratio) + (1.0 - phi) * guided


def fewstep_video_shift(
    tokens: int,
    *,
    shift_tokens: tuple[int, int] = (4290, 41400),
    shift_range: tuple[float, float] = (3.0, 22.141101),
    shift_max: float = 18.0,
) -> float:
    """Log-linear token-dependent video flow shift used by few-step SANA-Video 2.5."""

    lo, hi = shift_tokens
    a, b = shift_range
    ratio = min(1.0, max(0.0, (tokens - lo) / (hi - lo)))
    return min(math.exp(math.log(a) + (math.log(b) - math.log(a)) * ratio), shift_max)


def _parse_interval(value: object, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and len(value) == 2:
        low, high = float(value[0]), float(value[1])
        if low > high:
            raise ValueError(f"CFG sigma interval must satisfy low <= high, got ({low}, {high})")
        return (low, high)
    raise ValueError(f"CFG sigma interval must be a 2-element sequence, got {value!r}")


class SanaVideo25Scheduler:
    """Dual-clock stochastic flow scheduler for base SANA-Video 2.5 (30 steps)."""

    def __init__(
        self,
        *,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        video_cfg_high_noise: float = 3.0,
        video_cfg: float = 6.0,
        cfg_threshold: float = 0.85,
        audio_cfg: float = 7.0,
        video_cfg_interval: tuple[float, float] = (0.5, 1.0),
        audio_cfg_interval: tuple[float, float] = (0.3, 1.0),
        video_cfg_rescale: float = 0.7,
        eta: float = 0.6,
    ) -> None:
        if not 0.0 <= float(eta) <= 1.0:
            raise ValueError(f"eta must be in [0.0, 1.0], got {eta!r}")
        self.video_shift = float(video_shift)
        self.audio_shift = float(audio_shift)
        self.video_cfg_high_noise = float(video_cfg_high_noise)
        self.video_cfg = float(video_cfg)
        self.cfg_threshold = float(cfg_threshold)
        self.audio_cfg = float(audio_cfg)
        self.video_cfg_interval = (float(video_cfg_interval[0]), float(video_cfg_interval[1]))
        self.audio_cfg_interval = (float(audio_cfg_interval[0]), float(audio_cfg_interval[1]))
        self.video_cfg_rescale = float(video_cfg_rescale)
        self.eta = float(eta)

    def schedule(
        self,
        sampling: SamplingConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[SchedulerStep]:
        del dtype
        video_shift = float(sampling.scheduler_options.get("video_shift", self.video_shift))
        clock = torch.linspace(1.0, 0.0, sampling.num_inference_steps + 1, device=device, dtype=torch.float32)
        sigmas = shift_sigma(clock, video_shift)
        return tuple(
            SchedulerStep(index=i, timestep=sigmas[i], next_timestep=sigmas[i + 1])
            for i in range(sampling.num_inference_steps)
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
        return self._stochastic_flow_step(
            latents=latents,
            velocity=model_output,
            s0=float(step.timestep),
            s1=float(step.next_timestep),
            eta=self.eta,
            generator=generator,
        )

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
        steps = sampling.num_inference_steps
        video_shift = float(options.get("video_shift", self.video_shift))
        audio_shift = float(options.get("audio_shift", self.audio_shift))
        cfg_threshold = float(options.get("cfg_threshold", self.cfg_threshold))
        video_cfg_interval = _parse_interval(options.get("video_cfg_interval"), self.video_cfg_interval)
        audio_cfg_interval = _parse_interval(options.get("audio_cfg_interval"), self.audio_cfg_interval)
        video_cfg_rescale = float(options.get("video_cfg_rescale", self.video_cfg_rescale))
        eta = float(options.get("eta", self.eta))
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0.0, 1.0], got {eta!r}")

        if "video_cfg" in options and options["video_cfg"] is not None:
            video_cfg = float(options["video_cfg"])
        else:
            video_cfg = float(sampling.guidance_scale)
        if "video_cfg_high_noise" in options and options["video_cfg_high_noise"] is not None:
            video_cfg_high_noise = float(options["video_cfg_high_noise"])
        else:
            video_cfg_high_noise = 1.0 if video_cfg == 1.0 else self.video_cfg_high_noise
        if "audio_cfg" in options and options["audio_cfg"] is not None:
            audio_cfg = float(options["audio_cfg"])
        else:
            audio_cfg = 1.0 if video_cfg == 1.0 else self.audio_cfg

        clock = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        video_sigmas = shift_sigma(clock, video_shift)
        audio_sigmas = shift_sigma(clock, audio_shift)

        schedule: list[MultiModalSchedulerStep] = []
        for i in range(steps):
            sv = float(video_sigmas[i])
            sa = float(audio_sigmas[i])
            wv = video_cfg_high_noise if sv > cfg_threshold else video_cfg
            wv = wv if video_cfg_interval[0] <= sv <= video_cfg_interval[1] else 1.0
            wa = audio_cfg if audio_cfg_interval[0] <= sa <= audio_cfg_interval[1] else 1.0
            schedule.append(
                MultiModalSchedulerStep(
                    index=i,
                    total_steps=steps,
                    timesteps={"video": video_sigmas[i], "audio": audio_sigmas[i]},
                    next_timesteps={"video": video_sigmas[i + 1], "audio": audio_sigmas[i + 1]},
                    guidance_scales={"video": wv, "audio": wa},
                    guidance_rescales={"video": video_cfg_rescale, "audio": 0.0},
                    options={"eta": eta},
                )
            )
        return tuple(schedule)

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
        eta = float(step.options.get("eta", self.eta))
        return self._stochastic_flow_step(
            latents=latents,
            velocity=model_output,
            s0=float(step.timesteps[modality]),
            s1=float(step.next_timesteps[modality]),
            eta=eta,
            generator=generator,
        )

    @staticmethod
    def _stochastic_flow_step(
        *,
        latents: Tensor,
        velocity: Tensor,
        s0: float,
        s1: float,
        eta: float,
        generator: torch.Generator,
    ) -> Tensor:
        x = latents.float()
        v = velocity.float()
        x0 = x - s0 * v
        eps = x + (1.0 - s0) * v
        if s1 > 0.0:
            noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
            eps = math.sqrt(1.0 - eta**2) * eps + eta * noise
        return (1.0 - s1) * x0 + s1 * eps


class SanaVideo25FewStepScheduler:
    """Distilled 4-step / 8-step guidance-free joint scheduler for SANA-Video 2.5."""

    def __init__(
        self,
        *,
        audio_shift: float = 2.0,
        shift_tokens: tuple[int, int] = (4290, 41400),
        shift_range: tuple[float, float] = (3.0, 22.141101),
        shift_max: float = 18.0,
    ) -> None:
        self.audio_shift = float(audio_shift)
        self.shift_tokens = (int(shift_tokens[0]), int(shift_tokens[1]))
        self.shift_range = (float(shift_range[0]), float(shift_range[1]))
        self.shift_max = float(shift_max)

    @staticmethod
    def _validate_steps(steps: int) -> tuple[float, ...]:
        if steps not in FEWSTEP_VIDEO_SIGMAS:
            raise ValueError(
                f"SANA-Video 2.5 few-step model supports {sorted(FEWSTEP_VIDEO_SIGMAS)} steps, got {steps}"
            )
        return FEWSTEP_VIDEO_SIGMAS[steps]

    def schedule(
        self,
        sampling: SamplingConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[SchedulerStep]:
        del dtype
        grid = self._validate_steps(sampling.num_inference_steps)
        sigmas = torch.tensor((*grid, 0.0), dtype=torch.float64).float().to(device)
        return tuple(
            SchedulerStep(index=i, timestep=sigmas[i], next_timestep=sigmas[i + 1])
            for i in range(sampling.num_inference_steps)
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
        x = latents.float() - step.timestep * model_output.float()
        if float(step.next_timestep) > 0.0:
            noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
            x.mul_(1.0 - step.next_timestep).add_(step.next_timestep * noise)
        return x

    def schedule_modalities(
        self,
        sampling: SamplingConfig,
        states: Mapping[str, ModalityState],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[MultiModalSchedulerStep]:
        del dtype
        steps = sampling.num_inference_steps
        grid = self._validate_steps(steps)
        if "video" not in states:
            raise KeyError("SanaVideo25FewStepScheduler requires a 'video' modality state")
        options = sampling.scheduler_options
        audio_shift = float(options.get("audio_shift", self.audio_shift))
        video_tokens = math.prod(states["video"].latent.shape[2:])
        video_shift = fewstep_video_shift(
            video_tokens,
            shift_tokens=self.shift_tokens,
            shift_range=self.shift_range,
            shift_max=self.shift_max,
        )
        video_sigmas = torch.tensor((*grid, 0.0), dtype=torch.float64)
        audio_sigmas = shift_sigma(shift_sigma(video_sigmas, 1.0 / video_shift), audio_shift)
        video_sigmas = video_sigmas.float().to(device)
        audio_sigmas = audio_sigmas.float().to(device)
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        return tuple(
            MultiModalSchedulerStep(
                index=i,
                total_steps=steps,
                timesteps={"video": video_sigmas[i], "audio": audio_sigmas[i]},
                next_timesteps={"video": video_sigmas[i + 1], "audio": audio_sigmas[i + 1]},
                target_timesteps={"video": zero, "audio": zero},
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
        x = latents.float() - step.timesteps[modality] * model_output.float()
        if step.index < step.total_steps - 1:
            next_sigma = step.next_timesteps[modality]
            noise = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=generator)
            x.mul_(1.0 - next_sigma).add_(next_sigma * noise)
        return x


def build_sana_video25_scheduler(context: ComponentBuildContext) -> SanaVideo25Scheduler:
    """Build the SANA-Video 2.5 base dual-clock stochastic flow scheduler."""

    options = context.component_options
    return SanaVideo25Scheduler(
        video_shift=float(options.get("video_shift", 12.0)),
        audio_shift=float(options.get("audio_shift", 3.0)),
        video_cfg_high_noise=float(options.get("video_cfg_high_noise", 3.0)),
        video_cfg=float(options.get("video_cfg", 6.0)),
        cfg_threshold=float(options.get("cfg_threshold", 0.85)),
        audio_cfg=float(options.get("audio_cfg", 7.0)),
        video_cfg_interval=_parse_interval(options.get("video_cfg_interval"), (0.5, 1.0)),
        audio_cfg_interval=_parse_interval(options.get("audio_cfg_interval"), (0.3, 1.0)),
        video_cfg_rescale=float(options.get("video_cfg_rescale", 0.7)),
        eta=float(options.get("eta", 0.6)),
    )


def build_sana_video25_fewstep_scheduler(context: ComponentBuildContext) -> SanaVideo25FewStepScheduler:
    """Build the SANA-Video 2.5 few-step (4/8-step) distilled joint scheduler."""

    options = context.component_options
    shift_tokens = options.get("shift_tokens", (4290, 41400))
    shift_range = options.get("shift_range", (3.0, 22.141101))
    return SanaVideo25FewStepScheduler(
        audio_shift=float(options.get("audio_shift", 2.0)),
        shift_tokens=(int(shift_tokens[0]), int(shift_tokens[1])),  # type: ignore[index]
        shift_range=(float(shift_range[0]), float(shift_range[1])),  # type: ignore[index]
        shift_max=float(options.get("shift_max", 18.0)),
    )


__all__ = [
    "FEWSTEP_VIDEO_SIGMAS",
    "SanaVideo25FewStepScheduler",
    "SanaVideo25Scheduler",
    "build_sana_video25_fewstep_scheduler",
    "build_sana_video25_scheduler",
    "fewstep_video_shift",
    "rescale_cfg",
    "shift_sigma",
]

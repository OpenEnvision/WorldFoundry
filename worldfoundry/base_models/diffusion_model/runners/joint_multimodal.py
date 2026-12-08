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

"""Framework-owned single-stage joint multi-modal diffusion execution.

Implements the ``joint-multimodal`` strategy for models that jointly denoise
coupled modalities (such as video + stereo audio) with per-modality noise
schedules, per-modality CFG scales/rescales, optional target sigmas, and a
shared step RNG stream.

Inputs: :class:`JointMultiModalComponents` assembled from canonical bindings.
Output: :class:`~..contracts.DiffusionOutput` with ``sample`` from the primary
``video`` artifact and auxiliary modality outputs in ``artifacts``.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from worldfoundry.core.execution.deadline import check_deadline

from ..contracts import (
    ConditionEncoder,
    Conditioning,
    DiffusionOutput,
    DiffusionRequest,
    LatentInitialization,
    ModalityState,
    MultiModalDenoiserInput,
    MultiModalDenoiserOutput,
    SamplingConfig,
)
from .multistage import MultiModalLatentDecoder


def _frozen_mapping(value: Mapping | None) -> Mapping:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, slots=True)
class MultiModalInitialization:
    """Initial modality states plus run-local shared conditioning and artifacts."""

    states: Mapping[str, ModalityState]
    conditioning: Mapping[str, object] = field(default_factory=dict)
    artifacts: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        states = dict(self.states)
        if not states:
            raise ValueError("MultiModalInitialization.states cannot be empty")
        if not all(isinstance(value, ModalityState) for value in states.values()):
            raise TypeError("MultiModalInitialization.states values must be ModalityState instances")
        object.__setattr__(self, "states", MappingProxyType(states))
        object.__setattr__(self, "conditioning", _frozen_mapping(self.conditioning))
        object.__setattr__(self, "artifacts", _frozen_mapping(self.artifacts))


@dataclass(frozen=True, slots=True)
class MultiModalSchedulerStep:
    """One immutable denoising step across coupled modalities."""

    index: int
    total_steps: int
    timesteps: Mapping[str, Tensor]
    next_timesteps: Mapping[str, Tensor]
    target_timesteps: Mapping[str, Tensor] | None = None
    guidance_scales: Mapping[str, float] = field(default_factory=dict)
    guidance_rescales: Mapping[str, float] = field(default_factory=dict)
    options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("MultiModalSchedulerStep.index must be non-negative")
        if self.total_steps <= 0:
            raise ValueError("MultiModalSchedulerStep.total_steps must be positive")
        if not self.timesteps:
            raise ValueError("MultiModalSchedulerStep.timesteps cannot be empty")
        if set(self.timesteps) != set(self.next_timesteps):
            raise ValueError("MultiModalSchedulerStep timesteps and next_timesteps keys must match")
        object.__setattr__(self, "timesteps", _frozen_mapping(self.timesteps))
        object.__setattr__(self, "next_timesteps", _frozen_mapping(self.next_timesteps))
        if self.target_timesteps is not None:
            object.__setattr__(self, "target_timesteps", _frozen_mapping(self.target_timesteps))
        object.__setattr__(
            self,
            "guidance_scales",
            MappingProxyType({str(k): float(v) for k, v in self.guidance_scales.items()}),
        )
        object.__setattr__(
            self,
            "guidance_rescales",
            MappingProxyType({str(k): float(v) for k, v in self.guidance_rescales.items()}),
        )
        object.__setattr__(self, "options", _frozen_mapping(self.options))


class MultiModalLatentInitializer:
    """Runtime surface for single-stage joint multi-modal latent initialization."""

    def initialize(
        self,
        request: DiffusionRequest,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor | LatentInitialization:
        initialized = self.initialize_modalities(
            request,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        if isinstance(initialized, MultiModalInitialization):
            states = initialized.states
            primary = states["video"].latent if "video" in states else next(iter(states.values())).latent
            return LatentInitialization(
                latents=primary,
                conditioning=initialized.conditioning,
                artifacts=initialized.artifacts,
            )
        states = initialized
        return states["video"].latent if "video" in states else next(iter(states.values())).latent

    def initialize_modalities(
        self,
        request: DiffusionRequest,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Mapping[str, ModalityState] | MultiModalInitialization:
        raise NotImplementedError


@runtime_checkable
class MultiModalScheduler(Protocol):
    """Scheduler protocol for coupled modalities with per-modality noise clocks."""

    def schedule_modalities(
        self,
        sampling: SamplingConfig,
        states: Mapping[str, ModalityState],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Sequence[MultiModalSchedulerStep]:
        """Build a sequence of per-modality scheduler steps."""

    def step_modality(
        self,
        modality: str,
        model_output: Tensor,
        step: MultiModalSchedulerStep,
        latents: Tensor,
        *,
        generator: torch.Generator,
    ) -> Tensor:
        """Advance one modality's latent by a single scheduler step."""


@dataclass(frozen=True, slots=True)
class JointMultiModalComponents:
    """Bound canonical roles for :class:`JointMultiModalDiffusionRunner`."""

    denoiser: object
    conditioner: ConditionEncoder
    latent_initializer: MultiModalLatentInitializer
    scheduler: MultiModalScheduler
    decoder: MultiModalLatentDecoder


def _rescale_guidance(cond: Tensor, guided: Tensor, phi: float) -> Tensor:
    dims = tuple(range(1, cond.ndim))
    ratio = cond.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return phi * (guided * ratio) + (1.0 - phi) * guided


class JointMultiModalDiffusionRunner:
    """Execute a single-stage joint multi-modal denoising loop."""

    def __init__(
        self,
        *,
        model_id: str,
        components: JointMultiModalComponents,
        device: str | torch.device,
        dtype: torch.dtype,
        step_noise_seed_offset: int | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.components = components
        self.device = torch.device(device)
        self.dtype = dtype
        self.step_noise_seed_offset = None if step_noise_seed_offset is None else int(step_noise_seed_offset)

    def _generator(self, seed: int) -> torch.Generator:
        try:
            generator = torch.Generator(device=self.device)
        except (RuntimeError, TypeError):
            generator = torch.Generator(device=self.device.type)
        return generator.manual_seed(int(seed))

    @staticmethod
    def _conditioning(
        conditioning: Conditioning,
        branch: str,
        *,
        step: MultiModalSchedulerStep,
        request_id: str | None = None,
    ) -> Mapping[str, object]:
        values = dict(conditioning.shared)
        values.update(conditioning.positive if branch == "positive" else conditioning.negative)
        values["modality_timesteps"] = step.timesteps
        if step.target_timesteps is not None:
            values["target_timesteps"] = step.target_timesteps
        if request_id is not None:
            existing = values.get("request_id")
            if not (isinstance(existing, str) and existing.strip()):
                values["request_id"] = request_id
        return values

    def _end_denoiser_request(
        self,
        request_id: str,
        *,
        error: BaseException | None,
    ) -> None:
        denoiser = self.components.denoiser
        end_fn = getattr(denoiser, "end_request", None)
        if not callable(end_fn):
            end_fn = getattr(denoiser, "end_feature_cache_request", None)
        if not callable(end_fn):
            return
        try:
            end_fn(request_id, error=error)
        except BaseException as cleanup_error:
            if error is None:
                raise
            add_note = getattr(error, "add_note", None)
            if callable(add_note):
                add_note(f"denoiser request cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}")

    def _predict(
        self,
        *,
        states: Mapping[str, ModalityState],
        conditioning: Conditioning,
        step: MultiModalSchedulerStep,
        request_id: str | None = None,
    ) -> MultiModalDenoiserOutput:
        primary_timestep = step.timesteps["video"] if "video" in step.timesteps else next(iter(step.timesteps.values()))

        def call(branch: str) -> MultiModalDenoiserOutput:
            output = self.components.denoiser(  # type: ignore[operator]
                MultiModalDenoiserInput(
                    modalities=states,
                    timestep=primary_timestep,
                    conditioning=self._conditioning(
                        conditioning,
                        branch,
                        step=step,
                        request_id=request_id,
                    ),
                    step_index=step.index,
                    total_steps=step.total_steps,
                    branch=branch,
                )
            )
            if not isinstance(output, MultiModalDenoiserOutput):
                raise TypeError("joint multimodal denoiser must return MultiModalDenoiserOutput")
            return output

        positive = call("positive")
        scales = {name: float(step.guidance_scales.get(name, 1.0)) for name in states}
        needs_cfg = bool(conditioning.negative) and any(scale != 1.0 for scale in scales.values())
        if not needs_cfg:
            return positive

        negative = call("negative")
        if set(positive.samples) != set(negative.samples):
            raise ValueError("positive and negative denoiser modalities must match")

        guided_samples: dict[str, Tensor] = {}
        for name, cond_pred in positive.samples.items():
            scale = scales.get(name, 1.0)
            if scale == 1.0:
                guided_samples[name] = cond_pred
                continue
            uncond_pred = negative.samples[name]
            guided = uncond_pred + scale * (cond_pred - uncond_pred)
            rescale_phi = float(step.guidance_rescales.get(name, 0.0))
            if rescale_phi > 0.0:
                guided = _rescale_guidance(cond_pred, guided, rescale_phi)
            guided_samples[name] = guided

        return MultiModalDenoiserOutput(
            samples=guided_samples,
            extras={"positive": positive.extras, "negative": negative.extras},
        )

    @staticmethod
    def _validate_states(states: Mapping[str, ModalityState]) -> dict[str, ModalityState]:
        result = dict(states)
        if not result:
            raise ValueError("joint multimodal initializer returned no modalities")
        if not all(isinstance(value, ModalityState) for value in result.values()):
            raise TypeError("joint multimodal initializer values must be ModalityState instances")
        return result

    @torch.no_grad()
    def run(self, request: DiffusionRequest) -> DiffusionOutput:
        deadline_value = request.inputs.get("deadline_monotonic")
        deadline = float(deadline_value) if deadline_value is not None else None
        check_deadline(deadline, stage="prompt conditioning")

        generator = self._generator(request.sampling.seed)
        conditioning = self.components.conditioner.encode(
            request,
            device=self.device,
            dtype=self.dtype,
        )
        if not isinstance(conditioning, Conditioning):
            raise TypeError("conditioner.encode must return Conditioning")

        check_deadline(deadline, stage="conditioned request resolution")
        resolve_request = getattr(self.components.conditioner, "resolve_request", None)
        if callable(resolve_request):
            request = resolve_request(request, conditioning)
            if not isinstance(request, DiffusionRequest):
                raise TypeError("conditioner.resolve_request must return DiffusionRequest")

        raw_request_id = request.inputs.get("request_id")
        if isinstance(raw_request_id, str) and raw_request_id.strip():
            request_id = raw_request_id.strip()
        else:
            request_id = f"{self.model_id}-{uuid.uuid4().hex}"

        check_deadline(deadline, stage="latent initialization")
        initialized = self.components.latent_initializer.initialize_modalities(
            request,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )
        init_artifacts: dict[str, object] = {}
        if isinstance(initialized, MultiModalInitialization):
            states = self._validate_states(initialized.states)
            if initialized.conditioning:
                shared = dict(conditioning.shared)
                shared.update(initialized.conditioning)
                conditioning = Conditioning(
                    positive=conditioning.positive,
                    negative=conditioning.negative,
                    shared=shared,
                )
            init_artifacts.update(initialized.artifacts)
        else:
            states = self._validate_states(initialized)

        schedule = tuple(
            self.components.scheduler.schedule_modalities(
                request.sampling,
                states,
                device=self.device,
                dtype=self.dtype,
            )
        )
        if len(schedule) != request.sampling.num_inference_steps:
            raise ValueError(
                f"joint multimodal scheduler returned {len(schedule)} steps; "
                f"expected {request.sampling.num_inference_steps}"
            )

        step_generator = (
            generator
            if self.step_noise_seed_offset is None
            else self._generator(request.sampling.seed + self.step_noise_seed_offset)
        )
        scale_fn = getattr(self.components.scheduler, "scale_modality_input", None)

        run_error: BaseException | None = None
        try:
            for expected_index, step in enumerate(schedule):
                check_deadline(deadline, stage=f"step {expected_index + 1}")
                if not isinstance(step, MultiModalSchedulerStep):
                    raise TypeError("schedule_modalities must return MultiModalSchedulerStep items")
                if step.index != expected_index:
                    raise ValueError("scheduler step indices must be contiguous and zero-based")
                if set(step.timesteps) != set(states):
                    raise ValueError("scheduler step timesteps must match initialized modalities")

                if callable(scale_fn):
                    model_states = {
                        name: state.with_updates(latent=scale_fn(name, state.latent, step))
                        for name, state in states.items()
                    }
                else:
                    model_states = states

                prediction = self._predict(
                    states=model_states,
                    conditioning=conditioning,
                    step=step,
                    request_id=request_id,
                )
                if set(prediction.samples) != set(states):
                    raise ValueError("joint denoiser output modalities must match initialized states")

                next_states: dict[str, ModalityState] = {}
                for name, state in states.items():
                    denoised = prediction.samples[name]
                    if denoised.shape != state.latent.shape:
                        raise ValueError(f"{name} denoiser output shape does not match its latent state")
                    latent = self.components.scheduler.step_modality(
                        name,
                        denoised,
                        step,
                        state.latent,
                        generator=step_generator,
                    )
                    if state.denoise_mask.numel() > 0 and state.clean_latent.numel() > 0:
                        latent = latent * state.denoise_mask + state.clean_latent * (1.0 - state.denoise_mask)
                    next_states[name] = state.with_updates(latent=latent)
                states = next_states
        except BaseException as exc:
            run_error = exc
            raise
        finally:
            self._end_denoiser_request(request_id, error=run_error)

        check_deadline(deadline, stage="media decoding")
        decoder = self.components.decoder
        if getattr(decoder, "uses_run_generator", False):
            decoded = dict(decoder.decode_modalities(states, request, generator=generator))
        else:
            decoded = dict(decoder.decode_modalities(states, request))
        check_deadline(deadline, stage="decoded output delivery")

        artifacts: dict[str, object] = {**init_artifacts, **decoded}
        try:
            sample = artifacts["video"]
        except KeyError as error:
            raise KeyError("joint multimodal decoder must return a 'video' artifact") from error
        if not isinstance(sample, Tensor):
            raise TypeError("the primary 'video' artifact must be a tensor")

        final_latents = states["video"].latent if "video" in states else next(iter(states.values())).latent
        return DiffusionOutput(
            sample=sample,
            latents=final_latents,
            artifacts=artifacts,
            metadata={
                "model_id": self.model_id,
                "seed": request.sampling.seed,
                "num_inference_steps": request.sampling.num_inference_steps,
                "execution_strategy": "joint-multimodal",
            },
        )


__all__ = [
    "JointMultiModalComponents",
    "JointMultiModalDiffusionRunner",
    "MultiModalInitialization",
    "MultiModalLatentInitializer",
    "MultiModalScheduler",
    "MultiModalSchedulerStep",
]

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

"""SANA-Video 2.5 catalog, recipe, binding, and public pipeline integration contracts."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from worldfoundry.base_models.diffusion_model.recipes.registry import default_native_diffusion_registry
from worldfoundry.pipelines.sana_video25 import SanaVideo25FewStepPipeline, SanaVideo25Pipeline
from worldfoundry.zoo.bindings import load_pipeline_binding_registry
from worldfoundry.zoo.catalog import load_model_zoo_registry

pytestmark = pytest.mark.unit


class _FakeNativePipeline:
    def __init__(self, model_id: str, sample: torch.Tensor | None = None, audio: torch.Tensor | None = None) -> None:
        self.model_id = model_id
        self.sample = sample
        self.audio = audio
        self.requests: list[Any] = []

    def __call__(self, request: Any) -> SimpleNamespace:
        self.requests.append(request)
        if self.sample is None:
            raise AssertionError("invalid inputs must fail before native generation")
        artifacts: dict[str, Any] = {"video": self.sample}
        if self.audio is not None:
            artifacts["audio"] = self.audio
            artifacts["audio_sampling_rate"] = 32000
        return SimpleNamespace(
            sample=self.sample,
            latents=torch.zeros(1, 128, 2, 2, 2),
            artifacts=artifacts,
            metadata={"backend": "native", "execution_strategy": "joint-multimodal"},
        )


@pytest.mark.parametrize(
    ("model_id", "expected_cls", "expected_fewstep", "aliases"),
    [
        (
            "sana-video-2.5",
            SanaVideo25Pipeline,
            False,
            ("sana-video2.5", "sana-video25", "sana-video-2.5-base", "Efficient-Large-Model/SANA-Video_2.5"),
        ),
        (
            "sana-video-2.5-fewstep",
            SanaVideo25FewStepPipeline,
            True,
            ("sana-video2.5-fewstep", "sana-video25-fewstep"),
        ),
    ],
)
def test_recipe_and_catalog_binding_resolve_sana_video25(
    model_id: str,
    expected_cls: type[SanaVideo25Pipeline],
    expected_fewstep: bool,
    aliases: tuple[str, ...],
) -> None:
    registry = default_native_diffusion_registry()
    recipe = registry.resolve(model_id)
    assert recipe.model_id == model_id
    assert recipe.execution.strategy == "joint-multimodal"
    assert recipe.execution.options["step_noise_seed_offset"] == 7919
    assert recipe.options["fewstep"] is expected_fewstep
    assert set(recipe.checkpoints) == {"dit", "text-encoder", "video-vae", "audio-vae"}
    for alias in aliases:
        assert registry.resolve(alias).model_id == model_id

    entry = load_model_zoo_registry().get(model_id)
    assert entry.model_id == "sana-video-2.5"
    binding = load_pipeline_binding_registry().get(model_id)
    assert binding.pipeline_target is not None
    module_name, class_name = binding.pipeline_target.split(":", 1)
    resolved_cls = getattr(importlib.import_module(module_name), class_name)
    assert resolved_cls is expected_cls

    plan = expected_cls.plan()
    assert plan["model_id"] == model_id
    assert plan["backend"] == "worldfoundry-native-diffusion"
    assert plan["native_inference"] is True
    assert plan["blocked"] is False


def test_from_pretrained_forwards_lora_overrides_and_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from worldfoundry.base_models.diffusion_model import NativeDiffusionPipeline

    sana_root = tmp_path / "Efficient-Large-Model--SANA-Video_2.5"
    (sana_root / "text_encoder").mkdir(parents=True)
    ltx_root = tmp_path / "Efficient-Large-Model--LTX-2.3-Diffusers"
    ltx_root.mkdir()
    h3_root = tmp_path / "MiniMaxAI--MiniMax-H3"
    h3_root.mkdir()
    lora_file = tmp_path / "adapter.safetensors"
    lora_file.write_bytes(b"")

    captured: dict[str, Any] = {}

    def fake_load(cls: type[NativeDiffusionPipeline], model_id: str, **kwargs: Any) -> SimpleNamespace:
        del cls
        captured.update(model_id=model_id, **kwargs)
        return SimpleNamespace(model_id=model_id)

    monkeypatch.setattr(NativeDiffusionPipeline, "from_pretrained", classmethod(fake_load))
    pipeline = SanaVideo25Pipeline.from_pretrained(
        model_path=str(sana_root),
        device="cpu",
        lora_path=str(lora_file),
        prompt_mode="rewrite",
        tiled=True,
    )

    assert pipeline.model_id == "sana-video-2.5"
    assert captured["model_id"] == "sana-video-2.5"
    assert captured["policy"].device == torch.device("cpu")
    assert captured["checkpoint_overrides"] == {
        "dit": str(sana_root),
        "text-encoder": str(sana_root),
        "video-vae": str(ltx_root),
        "audio-vae": str(h3_root),
    }
    assert captured["component_options"] == {
        "denoiser:main": {"lora_path": str(lora_file)},
        "conditioner:main": {"prompt_mode": "rewrite"},
        "decoder:main": {"tiled": True},
    }


def test_pipeline_call_defaults_fewstep_and_audio_muxing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = torch.zeros(1, 3, 8, 64, 64)
    audio = torch.zeros(1, 2, 10667)

    base_native = _FakeNativePipeline("sana-video-2.5", sample=sample, audio=audio)
    base_pipe = SanaVideo25Pipeline(native_pipeline=base_native, device="cpu")
    result = base_pipe(prompt="drummer on buckets", seed=42, return_dict=True)
    req = base_native.requests[0]
    assert (req.height, req.width, req.num_frames) == (768, 1344, 121)
    assert req.sampling.num_inference_steps == 30
    assert req.sampling.guidance_scale == 6.0
    assert req.sampling.scheduler_options["video_shift"] == 12.0
    assert req.sampling.scheduler_options["audio_shift"] == 3.0
    assert req.inputs["fps"] == 24
    assert req.inputs["prompt_mode"] == "fast"
    assert result["audio"] is audio
    assert result["audio_sampling_rate"] == 32000

    fs_native = _FakeNativePipeline("sana-video-2.5-fewstep", sample=sample, audio=audio)
    fs_pipe = SanaVideo25FewStepPipeline(native_pipeline=fs_native, device="cpu")
    fs_pipe(prompt="drummer on buckets", steps=4, return_dict=True)
    fs_req = fs_native.requests[0]
    assert fs_req.sampling.num_inference_steps == 4
    assert fs_req.sampling.guidance_scale == 1.0
    assert fs_req.sampling.scheduler_options["audio_shift"] == 2.0

    # Prompt-only contract rejects image/video inputs before generation.
    with pytest.raises(ValueError, match="does not accept image inputs"):
        base_pipe(prompt="test", images=object())
    with pytest.raises(ValueError, match="does not accept video inputs"):
        base_pipe(prompt="test", video=object())

    # Audio muxing path through NativeVisualDiffusionPipeline._format_output.
    mux_calls: list[tuple[str, str, bool]] = []
    video_out = tmp_path / "clip.mp4"

    def fake_save_video(tensor: Any, path: str | Path, **kwargs: Any) -> str:
        del tensor, kwargs
        out = Path(path)
        out.write_bytes(b"video")
        return str(out)

    def fake_mux(video_path: str | Path, audio_path: str | Path, **kwargs: Any) -> str:
        assert Path(audio_path).is_file()
        mux_calls.append((str(video_path), str(audio_path), bool(kwargs.get("shortest", True))))
        return str(video_path)

    monkeypatch.setattr("worldfoundry.pipelines.native_diffusion.save_image_or_video_tensor", fake_save_video)
    monkeypatch.setattr("worldfoundry.core.media.codecs.audio.mux_audio_video", fake_mux)

    saved = base_pipe(prompt="drummer on buckets", output_path=video_out)
    assert saved == str(video_out)
    assert len(mux_calls) == 1
    assert mux_calls[0][0] == str(video_out)
    assert mux_calls[0][2] is False

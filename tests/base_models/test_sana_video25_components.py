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

"""Weight-free unit and numerical contracts for SANA-Video 2.5 native components."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from worldfoundry.base_models.diffusion_model.components import (
    ComponentBuildContext,
    ComponentKey,
    ComponentKind,
)
from worldfoundry.base_models.diffusion_model.contracts import (
    Conditioning,
    DiffusionRequest,
    ModalityState,
    SamplingConfig,
)
from worldfoundry.base_models.diffusion_model.loaders import CheckpointSpec
from worldfoundry.base_models.diffusion_model.models.autoencoders.ltx.component import (
    DiffusersLTX2TensorVideoCodec,
)
from worldfoundry.base_models.diffusion_model.models.autoencoders.sana import (
    SanaVideo25MediaDecoder,
    StereoAudioVAECodec,
)
from worldfoundry.base_models.diffusion_model.models.denoisers.sana_video25 import (
    SanaVideo25Denoiser,
    build_sana_video25_denoiser,
)
from worldfoundry.base_models.diffusion_model.models.encoders.sana import (
    SanaVideo25Qwen3VLConditioner,
    format_av_prompt,
    parse_av_prompt,
)
from worldfoundry.base_models.diffusion_model.models.initializers.sana_video25 import (
    SanaVideo25LatentInitializer,
    initial_sana_video25_noise,
    resolve_sana_video25_geometry,
)
from worldfoundry.base_models.diffusion_model.models.networks.sana.sana_video25 import (
    LoRALinear,
    SanaVideo25,
    SanaVideo25Module,
    add_lora,
    enable_fewstep,
    merge_lora,
)
from worldfoundry.base_models.diffusion_model.optimizations import RuntimePolicy
from worldfoundry.base_models.diffusion_model.runners import (
    JointMultiModalComponents,
    JointMultiModalDiffusionRunner,
)
from worldfoundry.base_models.diffusion_model.schedulers import (
    SanaVideo25FewStepScheduler,
    SanaVideo25Scheduler,
)
from worldfoundry.base_models.diffusion_model.schedulers.sana_video25 import (
    FEWSTEP_VIDEO_SIGMAS,
    fewstep_video_shift,
    shift_sigma,
)

pytestmark = pytest.mark.unit


_TINY_MODEL_CONFIG: dict[str, Any] = {
    "depth": 4,
    "hidden_size": 64,
    "num_heads": 4,
    "patch_size": (1, 1, 1),
    "in_channels": 8,
    "caption_channels": 64,
    "text_channels": 96,
    "text_group_channels": 16,
    "linear_head_dim": 16,
    "softmax_head_dim": 32,
    "attn_res_block_size": 2,
    "softmax_ratio": 0.25,
    "audio_latent_channels": 8,
    "audio_hidden_size": 32,
    "audio_num_heads": 4,
    "audio_mlp_ratio": 2.0,
    "temporal_stride": 8,
}


def test_sana_video25_meta_parameter_counts_and_fewstep_topology() -> None:
    with torch.device("meta"):
        model = SanaVideo25()
    assert sum(param.numel() for param in model.parameters()) == 16_917_427_648

    enable_fewstep(model)
    assert model.video.delta_embedder is not None
    assert model.audio.t_delta_embedder is not None
    assert model.audio.video_t_delta_embedder is not None

    with torch.device("meta"):
        lora_model = SanaVideo25()
    add_lora(lora_model, rank=32, alpha=32.0)
    trainable = sum(param.numel() for param in lora_model.parameters() if param.requires_grad)
    assert trainable == 261_468_160


def test_sana_video25_tiny_forward_fewstep_identity_and_lora_merge() -> None:
    torch.manual_seed(0)
    model = SanaVideo25Module(**_TINY_MODEL_CONFIG, use_xformers=False).eval()

    video = torch.randn(1, 8, 2, 2, 2)
    audio = torch.randn(1, 8, 8)
    video_sigma = torch.tensor([0.75])
    audio_sigma = torch.tensor([0.5])
    text = torch.randn(1, 6, 96)
    text_mask = torch.tensor([[True, True, True, True, False, False]])
    fps = torch.tensor([24.0])

    with torch.no_grad():
        v_base, a_base = model(video, audio, video_sigma, audio_sigma, text, text_mask, fps)
    assert v_base.shape == video.shape
    assert a_base.shape == audio.shape
    assert torch.isfinite(v_base).all() and torch.isfinite(a_base).all()

    enable_fewstep(model)
    zero = torch.zeros(1)
    with torch.no_grad():
        v_fs, a_fs = model(
            video,
            audio,
            video_sigma,
            audio_sigma,
            text,
            text_mask,
            fps,
            target_video_sigma=zero,
            target_audio_sigma=zero,
        )
    assert torch.allclose(v_base, v_fs, atol=1e-6)
    assert torch.allclose(a_base, a_fs, atol=1e-6)

    with pytest.raises(ValueError, match="Target sigmas are required"):
        with torch.no_grad():
            model(video, audio, video_sigma, audio_sigma, text, text_mask, fps)

    add_lora(model, rank=4, alpha=8.0)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            nn.init.normal_(module.lora_b.weight, std=0.05)
    with torch.no_grad():
        v_lora, a_lora = model(
            video,
            audio,
            video_sigma,
            audio_sigma,
            text,
            text_mask,
            fps,
            target_video_sigma=zero,
            target_audio_sigma=zero,
        )
    assert not torch.allclose(v_base, v_lora)

    merge_lora(model)
    assert not any(isinstance(module, LoRALinear) for module in model.modules())
    with torch.no_grad():
        v_merged, a_merged = model(
            video,
            audio,
            video_sigma,
            audio_sigma,
            text,
            text_mask,
            fps,
            target_video_sigma=zero,
            target_audio_sigma=zero,
        )
    assert torch.allclose(v_lora, v_merged, atol=1e-5)
    assert torch.allclose(a_lora, a_merged, atol=1e-5)


def test_sana_video25_av_prompt_and_geometry_contracts() -> None:
    plain = "A drummer plays on buckets in the rain"
    assert parse_av_prompt(plain) is None
    formatted = format_av_prompt(plain)
    assert formatted == f"integrated_multimodal_description: {plain}"
    assert format_av_prompt(formatted) == formatted

    structured = (
        "integrated_multimodal_description: [Shot 1] Rain on cobblestones.\n"
        "overall_soundscape: Steady rain and distant traffic.\n"
        "non_diegetic_music: N/A"
    )
    parsed = parse_av_prompt(structured)
    assert parsed == {
        "integrated_multimodal_description": "[Shot 1] Rain on cobblestones.",
        "overall_soundscape": "Steady rain and distant traffic.",
        "non_diegetic_music": "N/A",
    }

    req_121 = DiffusionRequest(prompt="test", height=768, width=1344, num_frames=121, inputs={"fps": 24})
    geom_121 = resolve_sana_video25_geometry(req_121)
    assert geom_121.video_shape == (1, 128, 16, 24, 42)
    assert geom_121.audio_shape == (1, 200, 64)
    assert geom_121.num_audio_samples == 160_000

    req_120 = DiffusionRequest(prompt="test", height=768, width=1344, num_frames=120, inputs={"fps": 24})
    assert resolve_sana_video25_geometry(req_120) == geom_121

    req_dur = DiffusionRequest(prompt="test", height=768, width=1344, num_frames=1, inputs={"fps": 24, "duration": 5})
    assert resolve_sana_video25_geometry(req_dur) == geom_121

    with pytest.raises(ValueError, match="divisible by 32"):
        resolve_sana_video25_geometry(DiffusionRequest(prompt="test", height=750, width=1344, num_frames=121))
    with pytest.raises(ValueError, match="num_frames"):
        resolve_sana_video25_geometry(DiffusionRequest(prompt="test", height=768, width=1344, num_frames=15))

    v1, a1 = initial_sana_video25_noise((1, 4, 2, 2, 2), (1, 5, 4), seed=42, device=torch.device("cpu"))
    v2, a2 = initial_sana_video25_noise((1, 4, 2, 2, 2), (1, 5, 4), seed=42, device=torch.device("cpu"))
    v3, a3 = initial_sana_video25_noise((1, 4, 2, 2, 2), (1, 5, 4), seed=43, device=torch.device("cpu"))
    assert torch.equal(v1, v2) and torch.equal(a1, a2)
    assert not torch.equal(v1, v3) and not torch.equal(a1, a3)


def test_sana_video25_schedulers_base_and_fewstep() -> None:
    empty = torch.empty(0)
    states = {
        "video": ModalityState(torch.zeros(1, 128, 16, 24, 42), empty, empty, empty),
        "audio": ModalityState(torch.zeros(1, 200, 64), empty, empty, empty),
    }

    base = SanaVideo25Scheduler()
    steps = base.schedule_modalities(
        SamplingConfig(num_inference_steps=30, guidance_scale=6.0, seed=0),
        states,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert len(steps) == 30
    assert float(steps[0].timesteps["video"]) == 1.0
    assert float(steps[0].timesteps["audio"]) == 1.0
    assert steps[0].guidance_scales["video"] == 3.0
    assert steps[0].guidance_scales["audio"] == 7.0
    assert steps[0].guidance_rescales == {"video": 0.7, "audio": 0.0}
    assert float(steps[-1].next_timesteps["video"]) == 0.0
    assert float(steps[-1].next_timesteps["audio"]) == 0.0
    assert any(step.guidance_scales["video"] == 6.0 for step in steps)
    assert any(step.guidance_scales["audio"] == 1.0 for step in steps)

    uncond_off = base.schedule_modalities(
        SamplingConfig(num_inference_steps=4, guidance_scale=1.0, seed=0),
        states,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert all(step.guidance_scales == {"video": 1.0, "audio": 1.0} for step in uncond_off)

    fewstep = SanaVideo25FewStepScheduler()
    fs_steps = fewstep.schedule_modalities(
        SamplingConfig(num_inference_steps=8, guidance_scale=1.0, seed=0),
        states,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert len(fs_steps) == 8
    expected_v_shift = fewstep_video_shift(16 * 24 * 42)
    expected_v = torch.tensor(FEWSTEP_VIDEO_SIGMAS[8] + (0.0,), dtype=torch.float64)
    expected_a = shift_sigma(shift_sigma(expected_v, 1.0 / expected_v_shift), 2.0).float()
    assert torch.allclose(fs_steps[3].timesteps["audio"], expected_a[3], atol=1e-7)
    assert fs_steps[0].target_timesteps is not None
    assert float(fs_steps[0].target_timesteps["video"]) == 0.0
    assert float(fs_steps[0].target_timesteps["audio"]) == 0.0

    with pytest.raises(ValueError, match="supports"):
        fewstep.schedule_modalities(
            SamplingConfig(num_inference_steps=6, guidance_scale=1.0, seed=0),
            states,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


class _DummyTokenOutput(dict):
    def __init__(self, input_ids: Tensor, attention_mask: Tensor) -> None:
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def to(self, device: torch.device) -> _DummyTokenOutput:
        return _DummyTokenOutput(self.input_ids.to(device), self.attention_mask.to(device))


class _DummyTokenizer:
    def __init__(self) -> None:
        self.padding_side = "right"
        self.seen_texts: list[str] = []

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        max_length: int | None = None,
        padding: str | bool = False,
        truncation: bool = False,
        add_special_tokens: bool = False,
        return_tensors: str | None = None,
    ) -> _DummyTokenOutput | SimpleNamespace:
        del add_special_tokens
        if isinstance(texts, str):
            ids = [1 + (sum(ord(c) for c in tok) % 29) for tok in texts.split()]
            return SimpleNamespace(input_ids=ids)
        self.seen_texts.extend(texts)
        rows = [[1 + (sum(ord(c) for c in tok) % 29) for tok in text.split()] for text in texts]
        if max_length is not None and truncation:
            rows = [row[:max_length] for row in rows]
        width = max_length if (padding == "max_length" and max_length is not None) else max(len(r) for r in rows)
        input_ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            if self.padding_side == "left":
                input_ids[i, width - len(row) :] = torch.tensor(row, dtype=torch.long)
                mask[i, width - len(row) :] = 1
            else:
                input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
                mask[i, : len(row)] = 1
        return _DummyTokenOutput(input_ids, mask)


class _DummyLanguageModel(nn.Module):
    def __init__(self, hidden_size: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)
        self.num_layers = num_layers

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states, use_cache
        base = self.embed(input_ids)
        states = tuple(base * float(layer + 1) for layer in range(self.num_layers + 1))
        return SimpleNamespace(hidden_states=states)


def test_qwen3_vl_conditioner_left_pad_raw_negative_and_rewriter() -> None:
    tokenizer = _DummyTokenizer()
    lm = _DummyLanguageModel(hidden_size=16, num_layers=3)
    rewritten_calls: list[tuple[tuple[str, ...], float]] = []

    def fake_rewriter(prompts: Sequence[str], duration: float) -> list[str]:
        rewritten_calls.append((tuple(prompts), duration))
        return [f"integrated_multimodal_description: rewritten {p}" for p in prompts]

    conditioner = SanaVideo25Qwen3VLConditioner(
        lm,
        tokenizer,
        layers=(1, 2, 3),
        max_length=16,
        encode_negative=True,
        rewriter_fn=fake_rewriter,
    )
    request = DiffusionRequest(prompt="rainy street", height=64, width=64, num_frames=121, inputs={"fps": 24})
    cond = conditioner.encode(request, device=torch.device("cpu"), dtype=torch.float32)

    pos_text = cond.positive["text"]
    pos_mask = cond.positive["text_mask"]
    neg_text = cond.negative["text"]
    assert isinstance(pos_text, Tensor) and pos_text.shape == (1, 16, 48)
    assert isinstance(pos_mask, Tensor) and pos_mask.dtype == torch.bool
    assert isinstance(neg_text, Tensor) and neg_text.shape == (1, 16, 48)
    # Positive gets structured header; negative stays raw empty string.
    assert "integrated_multimodal_description: rainy street" in tokenizer.seen_texts[0]
    assert "integrated_multimodal_description:" not in tokenizer.seen_texts[1]

    fewstep_cond = SanaVideo25Qwen3VLConditioner(
        lm, _DummyTokenizer(), layers=(1, 2, 3), max_length=16, encode_negative=False
    )
    assert fewstep_cond.encode(request, device=torch.device("cpu"), dtype=torch.float32).negative == {}

    rewrite_req = DiffusionRequest(
        prompt="street violin",
        height=64,
        width=64,
        num_frames=121,
        inputs={"fps": 24, "prompt_mode": "rewrite"},
    )
    conditioner.encode(rewrite_req, device=torch.device("cpu"), dtype=torch.float32)
    assert rewritten_calls == [(("street violin",), 5.0)]


class _MockMonoAudioVAE(nn.Module):
    hop_length = 4

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def encode(self, waveform: Tensor) -> Tensor:
        batch, _, samples = waveform.shape
        steps = samples // self.hop_length
        return waveform.reshape(batch, 1, steps, self.hop_length).mean(dim=-1).repeat(1, 4, 1)

    def decode(self, z: Tensor) -> Tensor:
        return z.mean(dim=1, keepdim=True).repeat_interleave(self.hop_length, dim=-1) * self.scale


class _MockVideoVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.ones(1))
        self.register_buffer("latents_mean", torch.zeros(8))
        self.register_buffer("latents_std", torch.ones(8))
        self.config = SimpleNamespace(scaling_factor=1.0)

    def decode(self, latents: Tensor, return_dict: bool = False) -> tuple[Tensor]:
        del return_dict
        b, _, t_lat, h_lat, w_lat = latents.shape
        frames = (t_lat - 1) * 8 + 1
        return (torch.zeros(b, 3, frames, h_lat * 32, w_lat * 32, device=latents.device, dtype=latents.dtype),)


def test_stereo_audio_codec_and_media_decoder_trim_and_latent_mode() -> None:
    audio_codec = StereoAudioVAECodec(
        _MockMonoAudioVAE(),
        latents_mean=[0.5, -0.5, 0.25, -0.25],
        latents_std=[2.0, 2.0, 2.0, 2.0],
        sample_rate=32000,
        hop_length=4,
        latent_channels=4,
    )
    latents = torch.randn(1, 10, 8)
    waveform = audio_codec.decode(latents, num_samples=37)
    assert waveform.shape == (1, 2, 37)
    assert waveform.dtype == torch.float32

    reencoded = audio_codec.encode(torch.randn(1, 2, 40))
    assert reencoded.shape == (1, 10, 8)

    video_codec = DiffusersLTX2TensorVideoCodec(_MockVideoVAE(), compute_device="cpu", compute_dtype=torch.float32)
    decoder = SanaVideo25MediaDecoder(video_codec, audio_codec, trim_closing_frame=True)

    empty = torch.empty(0)
    states = {
        "video": ModalityState(torch.zeros(1, 8, 2, 2, 2), empty, empty, empty),
        "audio": ModalityState(torch.zeros(1, 10, 8), empty, empty, empty),
    }
    request = DiffusionRequest(prompt="test", height=64, width=64, num_frames=9, inputs={"fps": 24})
    artifacts = decoder.decode_modalities(states, request)
    # 9 decoded frames trimmed to 8 (interval-closing frame removed)
    decoded_video = artifacts["video"]
    decoded_audio = artifacts["audio"]
    assert isinstance(decoded_video, Tensor) and decoded_video.shape == (1, 3, 8, 64, 64)
    assert isinstance(decoded_audio, Tensor) and decoded_audio.shape[0] == 1 and decoded_audio.shape[1] == 2
    assert artifacts["audio_sampling_rate"] == 32000

    latent_req = DiffusionRequest(
        prompt="test",
        height=64,
        width=64,
        num_frames=9,
        inputs={"fps": 24, "return_latent": True},
    )
    latent_artifacts = decoder.decode_modalities(states, latent_req)
    latent_video = latent_artifacts["video"]
    latent_audio = latent_artifacts["audio_latents"]
    assert isinstance(latent_video, Tensor) and latent_video.shape == (1, 8, 2, 2, 2)
    assert isinstance(latent_audio, Tensor) and latent_audio.shape == (1, 10, 8)


def test_native_loader_safetensors_lora_and_joint_multimodal_runner(tmp_path: Path) -> None:
    torch.manual_seed(3)
    base_module = SanaVideo25Module(**_TINY_MODEL_CONFIG, fewstep=False, use_xformers=False)
    base_ckpt = tmp_path / "base.safetensors"
    save_file(base_module.state_dict(), str(base_ckpt))

    fs_module = SanaVideo25Module(**_TINY_MODEL_CONFIG, fewstep=True, use_xformers=False)
    fs_ckpt = tmp_path / "fewstep.safetensors"
    save_file(fs_module.state_dict(), str(fs_ckpt))

    add_lora(base_module, rank=4, alpha=8.0)
    lora_tensors: dict[str, Tensor] = {}
    for name, param in base_module.named_parameters():
        if ".lora_" in name:
            if ".lora_b." in name:
                nn.init.normal_(param, std=0.02)
            lora_tensors[name] = param.detach().clone()
    lora_ckpt = tmp_path / "lora.safetensors"
    save_file(lora_tensors, str(lora_ckpt), metadata={"rank": "4", "alpha": "8.0"})

    denoiser = build_sana_video25_denoiser(
        ComponentBuildContext(
            model_id="sana-video-2.5",
            key=ComponentKey(ComponentKind.DENOISER),
            policy=RuntimePolicy(device=torch.device("cpu"), dtype=torch.float32),
            checkpoints={"weights": CheckpointSpec(str(base_ckpt))},
            component_options={"model_config": _TINY_MODEL_CONFIG, "lora_path": str(lora_ckpt)},
        )
    )
    assert isinstance(denoiser, SanaVideo25Denoiser)
    assert not any(isinstance(m, LoRALinear) for m in denoiser.model.modules())

    fs_denoiser = build_sana_video25_denoiser(
        ComponentBuildContext(
            model_id="sana-video-2.5-fewstep",
            key=ComponentKey(ComponentKind.DENOISER),
            policy=RuntimePolicy(device=torch.device("cpu"), dtype=torch.float32),
            checkpoints={"weights": CheckpointSpec(str(fs_ckpt))},
            component_options={"fewstep": True, "model_config": _TINY_MODEL_CONFIG},
        )
    )
    assert fs_denoiser.model.video.delta_embedder is not None

    class _FakeConditioner:
        def __init__(self, with_negative: bool) -> None:
            self.with_negative = with_negative

        def encode(self, request: DiffusionRequest, *, device: torch.device, dtype: torch.dtype) -> Conditioning:
            del dtype
            pos = {
                "text": torch.randn(request.batch_size, 4, 96, device=device),
                "text_mask": torch.ones(request.batch_size, 4, dtype=torch.bool, device=device),
            }
            neg = (
                {
                    "text": torch.zeros(request.batch_size, 4, 96, device=device),
                    "text_mask": torch.ones(request.batch_size, 4, dtype=torch.bool, device=device),
                }
                if self.with_negative
                else {}
            )
            return Conditioning(positive=pos, negative=neg)

    audio_codec = StereoAudioVAECodec(_MockMonoAudioVAE(), sample_rate=32000, hop_length=4, latent_channels=4)
    video_codec = DiffusersLTX2TensorVideoCodec(_MockVideoVAE(), compute_device="cpu", compute_dtype=torch.float32)
    decoder = SanaVideo25MediaDecoder(video_codec, audio_codec, trim_closing_frame=True)
    initializer = SanaVideo25LatentInitializer(video_channels=8, audio_channels=8, audio_hop_length=800)

    base_runner = JointMultiModalDiffusionRunner(
        model_id="sana-video-2.5",
        components=JointMultiModalComponents(
            denoiser=denoiser,
            conditioner=_FakeConditioner(with_negative=True),
            latent_initializer=initializer,
            scheduler=SanaVideo25Scheduler(),
            decoder=decoder,
        ),
        device="cpu",
        dtype=torch.float32,
        step_noise_seed_offset=7919,
    )
    base_out = base_runner.run(
        DiffusionRequest(
            prompt="drummer",
            height=64,
            width=64,
            num_frames=9,
            sampling=SamplingConfig(num_inference_steps=2, guidance_scale=6.0, seed=7),
            inputs={"fps": 24},
        )
    )
    assert base_out.sample.shape == (1, 3, 8, 64, 64)
    assert base_out.latents.shape == (1, 8, 2, 2, 2)
    base_audio = base_out.artifacts["audio"]
    assert isinstance(base_audio, Tensor) and base_audio.shape[0] == 1 and base_audio.shape[1] == 2
    assert base_out.metadata["execution_strategy"] == "joint-multimodal"

    fs_runner = JointMultiModalDiffusionRunner(
        model_id="sana-video-2.5-fewstep",
        components=JointMultiModalComponents(
            denoiser=fs_denoiser,
            conditioner=_FakeConditioner(with_negative=False),
            latent_initializer=initializer,
            scheduler=SanaVideo25FewStepScheduler(),
            decoder=decoder,
        ),
        device="cpu",
        dtype=torch.float32,
        step_noise_seed_offset=7919,
    )
    fs_out = fs_runner.run(
        DiffusionRequest(
            prompt="drummer",
            height=64,
            width=64,
            num_frames=9,
            sampling=SamplingConfig(num_inference_steps=4, guidance_scale=1.0, seed=7),
            inputs={"fps": 24},
        )
    )
    assert fs_out.sample.shape == (1, 3, 8, 64, 64)
    assert fs_out.artifacts["audio_sampling_rate"] == 32000


def test_checkpoint_directory_resolution_prefers_subfolders(tmp_path: Path) -> None:
    from worldfoundry.base_models.diffusion_model.models.autoencoders.ltx.component import (
        _ltx2_diffusers_upsample_types,
    )
    from worldfoundry.base_models.diffusion_model.models.autoencoders.sana.audio_video import (
        _resolve_audio_vae_directory,
    )
    from worldfoundry.base_models.diffusion_model.models.encoders.sana.qwen3_vl import (
        _resolve_qwen3_vl_directory,
    )

    # SANA-Video 2.5 repo root has its own config.json alongside text_encoder/.
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    nested_te = tmp_path / "text_encoder"
    nested_te.mkdir()
    (nested_te / "config.json").write_text("{}", encoding="utf-8")
    (nested_te / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    assert _resolve_qwen3_vl_directory(tmp_path) == nested_te
    assert _resolve_qwen3_vl_directory(nested_te) == nested_te

    nested_audio = tmp_path / "audio_vae"
    nested_audio.mkdir()
    (nested_audio / "config.json").write_text("{}", encoding="utf-8")
    assert _resolve_audio_vae_directory(tmp_path) == nested_audio
    assert _resolve_audio_vae_directory(nested_audio) == nested_audio

    assert _ltx2_diffusers_upsample_types(
        {"upsample_type": ["spatiotemporal", "spatiotemporal", "temporal", "spatial"]}
    ) == ("spatiotemporal", "spatiotemporal", "temporal", "spatial")
    assert _ltx2_diffusers_upsample_types(
        {"decoder_upsample_type": ["spatial", "temporal", "spatiotemporal", "spatiotemporal"]}
    ) == ("spatiotemporal", "spatiotemporal", "temporal", "spatial")

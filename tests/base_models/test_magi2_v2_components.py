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

"""Weight-free unit and upstream-parity tests for MAGI-2 (482B MoE) base model components."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from worldfoundry.base_models.diffusion_model.contracts import (
    DiffusionRequest,
    SamplingConfig,
)
from worldfoundry.base_models.diffusion_model.models.autoencoders.magi2.ear_vae import (
    EAR_VAE,
    Magi2EarAudioVAE,
)
from worldfoundry.base_models.diffusion_model.models.autoencoders.magi2.media_codec import (
    Magi2MediaDecoder,
)
from worldfoundry.base_models.diffusion_model.models.autoencoders.magi2.turbo_decoder import (
    TurboVAED,
    load_turbo_vaed_safetensors,
)
from worldfoundry.base_models.diffusion_model.models.autoencoders.magi2.video_vae import (
    WanVAE_,
)
from worldfoundry.base_models.diffusion_model.models.denoisers.magi2 import (
    INDEX_FILE,
    Magi2Denoiser,
    _read_tensor,
    load_magi2_transformer,
)
from worldfoundry.base_models.diffusion_model.models.encoders.magi2 import (
    AUDIO_PLACEHOLDER,
    RULES,
    USER_PROMPT_LABEL,
    LLMClient,
    Magi2Conditioner,
    Magi2JointTextEncoder,
    PromptEnhancer,
    render_markdown,
)
from worldfoundry.base_models.diffusion_model.models.initializers.magi2 import (
    Magi2LatentInitializer,
    resolve_magi2_geometry,
    sample_magi2_noise,
)
from worldfoundry.base_models.diffusion_model.models.networks.magi2.magi2_dit import (
    AUDIO,
    TEXT,
    VIDEO,
    ForwardContext,
    FourierRope,
    HyperConnection,
    Magi2MHCConfig,
    Magi2ModelConfig,
    Magi2MoEConfig,
    Magi2Transformer,
    MultiHeadMoE,
    apply_rope,
    attention_with_sinks,
    swiglu7,
)
from worldfoundry.base_models.diffusion_model.models.representations.magi2 import (
    MAGI2_SIZES,
    Magi2DataProxyConfig,
    Magi2References,
    Magi2Sequence,
    area_resize,
    latent_lengths,
    parse_groups,
    prepare_reference_image,
    resizecrop,
    split_groups,
    tail_frames,
)
from worldfoundry.base_models.diffusion_model.recipes.registry import (
    default_native_diffusion_registry,
)
from worldfoundry.base_models.diffusion_model.runners import (
    JointMultiModalComponents,
    JointMultiModalDiffusionRunner,
)
from worldfoundry.base_models.diffusion_model.schedulers import (
    Magi2FlowEulerScheduler,
)
from worldfoundry.base_models.diffusion_model.schedulers.magi2_euler import (
    shift_magi2_timestep,
)

pytestmark = pytest.mark.unit


def _tiny_config(*, use_multimodal_rope: bool = True) -> Magi2ModelConfig:
    return Magi2ModelConfig(
        num_layers=4,
        hidden_size=128,
        head_dim=32,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=32,
        intermediate_size=128,
        mm_layers=(0, 3),
        use_multimodal_rope=use_multimodal_rope,
        mhc_config=Magi2MHCConfig(num_stream=2),
        moe_config=Magi2MoEConfig(
            num_experts=6,
            top_k=2,
            route_scale=2.0,
            num_heads=2,
            moe_layers=(1, 2),
            expert_intermediate_size=32,
            shared_expert_intermediate_size=32,
            modality_specific_expert_intermediate_size=32,
            split_merge_intermediate_size=64,
        ),
    )


def _init_tiny_transformer(cfg: Magi2ModelConfig, *, seed: int = 0) -> Magi2Transformer:
    torch.manual_seed(seed)
    model = Magi2Transformer(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.is_floating_point():
                if name.endswith(".weight") and "norm" in name:
                    param.fill_(1.0)
                elif name.endswith(".sinks") or name.endswith(".bias"):
                    param.zero_()
                else:
                    param.normal_(0.0, 0.02)
        for name, buf in model.named_buffers():
            if "expert_bias" in name:
                buf.zero_()
    return model


# ---------------------------------------------------------------------------
# 1. Architecture topology & 482B parameter count
# ---------------------------------------------------------------------------


def test_magi2_482b_meta_topology_and_parameter_dtypes() -> None:
    cfg = Magi2ModelConfig()
    assert cfg.num_layers == 40
    assert cfg.hidden_size == 6144
    assert cfg.head_dim == 128
    assert cfg.num_heads_q == 64
    assert cfg.num_heads_kv == 8
    assert cfg.mm_layers == (0, 1, 38, 39)
    assert cfg.moe_config.moe_layers == tuple(range(2, 38))
    assert cfg.moe_config.split_merge_intermediate_size == 8192

    with torch.device("meta"):
        model = Magi2Transformer(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    # Released MAGI-2 has ~482B parameters across 40 layers (36 MoE + 4 dense).
    assert 480_000_000_000 < total_params < 485_000_000_000

    # RoPE rotates hidden_size // num_heads_q = 96 dims (12 bands * 4 axes * 2),
    # leaving the remaining 32 dims of head_dim=128 unrotated.
    assert model.pre_adapter.rope.head_dim == 96
    assert model.pre_adapter.rope.bands.shape == (12,)
    sd = model.state_dict()
    assert "pre_adapter.rope.bands" not in sd
    assert "block.layers.2.mlp.moe_mlp.router.expert_bias" in sd
    assert sd["block.layers.0.attention.linear_g.weight"].dtype == torch.float32
    assert sd["block.layers.0.attention.sinks"].shape == (64,)
    assert sd["block.layers.0.attention.sinks"].dtype == torch.float32
    assert sd["block.layers.2.mlp.moe_mlp.W_gate_up"].dtype == torch.bfloat16
    assert sd["block.layers.2.mlp.moe_mlp.W_down"].dtype == torch.bfloat16
    assert sd["block.layers.2.mhc_attn.proj.weight"].dtype == torch.float32
    assert sd["block.layers.2.mhc_attn.bias"].dtype == torch.float32


def test_magi2_config_from_dict_accepts_upstream_json_layout() -> None:
    raw = {
        "arch_config": {
            "num_layers": 4,
            "hidden_size": 128,
            "head_dim": 32,
            "num_heads_q": 4,
            "num_heads_kv": 2,
            "mm_layers": [0, 3],
            "mhc_config": {"num_stream": 2},
            "moe_config": {"num_experts": 8, "top_k": 2, "num_heads": 2, "moe_layers": [1, 2]},
        }
    }
    cfg = Magi2ModelConfig.from_dict(raw)
    assert cfg.mm_layers == (0, 3)
    assert cfg.moe_config.moe_layers == (1, 2)
    assert cfg.mhc_config.num_stream == 2


# ---------------------------------------------------------------------------
# 2. Core math primitives & numerical parity
# ---------------------------------------------------------------------------


def test_attention_with_sinks_gqa_matches_explicit_softmax_and_pads_zeros() -> None:
    torch.manual_seed(3)
    seq_len, valid, h_q, h_kv, head_dim = 10, 7, 8, 2, 16
    q = torch.randn(seq_len, h_q, head_dim, dtype=torch.bfloat16)
    k = torch.randn(seq_len, h_kv, head_dim, dtype=torch.bfloat16)
    v = torch.randn(seq_len, h_kv, head_dim, dtype=torch.bfloat16)
    sinks = torch.randn(h_q, dtype=torch.float32)

    actual = attention_with_sinks(q, k, v, sinks, valid)
    assert actual.shape == q.shape
    assert torch.equal(actual[valid:], torch.zeros_like(actual[valid:]))

    k_rep = k[:valid].repeat_interleave(h_q // h_kv, dim=1).float().transpose(0, 1)
    v_rep = v[:valid].repeat_interleave(h_q // h_kv, dim=1).float().transpose(0, 1)
    scores = q[:valid].float().transpose(0, 1) @ k_rep.transpose(-1, -2) * (head_dim**-0.5)
    probs = torch.softmax(torch.cat([scores, sinks[:, None, None].expand(h_q, valid, 1)], dim=-1), dim=-1)[..., :valid]
    expected = (probs @ v_rep).transpose(0, 1).to(q.dtype)
    torch.testing.assert_close(actual[:valid], expected, atol=1e-2, rtol=1e-2)

    if torch.cuda.is_available():
        cuda_out = attention_with_sinks(q.cuda(), k.cuda(), v.cuda(), sinks.cuda(), valid).cpu()
        assert torch.equal(cuda_out[valid:], torch.zeros_like(cuda_out[valid:]))
        torch.testing.assert_close(cuda_out[:valid].float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_fourier_rope_and_partial_rotation_preserve_tail_dims() -> None:
    rope = FourierRope(head_dim=96, multimodal=True)
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        ],
        dtype=torch.float32,
    )
    emb = rope(coords)
    assert emb.shape == (2, 96)

    x = torch.randn(2, 4, 128, dtype=torch.float32)
    rotated = apply_rope(x, emb)
    assert rotated.dtype == torch.bfloat16
    assert rotated.shape == (2, 4, 128)
    # Trailing 32 dimensions outside rope width must be untouched (up to bf16 cast).
    torch.testing.assert_close(rotated[..., 96:], x[..., 96:].bfloat16(), atol=0.0, rtol=0.0)


def test_hyperconnection_sinkhorn_produces_doubly_stochastic_mixing() -> None:
    torch.manual_seed(5)
    mhc = HyperConnection(n=4, c=16, num_modality=1)
    with torch.no_grad():
        mhc.proj.weight.normal_(0.0, 0.1)
        mhc.bias.zero_()
    s = torch.randn(5, 4, 16, dtype=torch.bfloat16)
    ctx = ForwardContext(torch.zeros(5, dtype=torch.long), valid=5)
    h_post, h_res, mixed = mhc.pre(s, ctx)
    assert h_post.shape == (5, 4)
    assert h_res.shape == (5, 4, 4)
    assert mixed.shape == (5, 16)
    torch.testing.assert_close(h_res.float().sum(dim=-1), torch.ones(5, 4), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(h_res.float().sum(dim=-2), torch.ones(5, 4), atol=2e-2, rtol=2e-2)


def test_swiglu7_clamping_and_formula() -> None:
    x = torch.tensor([[10.0, -10.0, 2.0, 3.0]], dtype=torch.float32)
    out = swiglu7(x)
    g = torch.tensor([[7.0, -10.0]])
    lin = torch.tensor([[2.0, 3.0]])
    expected = g * torch.sigmoid(1.702 * g) * (lin + 1.0)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


def test_magi2_transformer_forward_and_layer_offload_parity() -> None:
    cfg = _tiny_config()
    model = _init_tiny_transformer(cfg, seed=1)
    seq = Magi2Sequence(
        Magi2DataProxyConfig(),
        grid=(2, 2, 2),
        fps=25.0,
        stride=4,
        audio_len=4,
        text=torch.randn(3, cfg.text_in_channels, dtype=torch.bfloat16),
        refs=Magi2References(),
        device="cpu",
    )
    video = torch.randn(48, 2, 2, 2)
    audio = torch.randn(4, 64)
    video_t = torch.tensor([0.75, 0.75])

    v_res, a_res = seq.forward(model, video, video_t, audio, audio_t=0.5)
    assert v_res.shape == video.shape and v_res.dtype == torch.float32 and torch.isfinite(v_res).all()
    assert a_res.shape == audio.shape and a_res.dtype == torch.float32 and torch.isfinite(a_res).all()

    # Layer offload on CPU matches resident forward identically and keeps params on CPU.
    model.block.layer_offload_device = torch.device("cpu")
    v_off, a_off = seq.forward(model, video, video_t, audio, audio_t=0.5)
    torch.testing.assert_close(v_res, v_off, atol=0.0, rtol=0.0)
    torch.testing.assert_close(a_res, a_off, atol=0.0, rtol=0.0)
    assert all(p.device.type == "cpu" for p in model.block.parameters())


# ---------------------------------------------------------------------------
# 3. Sharded checkpoint loader and EP head slicing
# ---------------------------------------------------------------------------


def test_load_magi2_transformer_sharded_and_ep_head_slicing(tmp_path: Path) -> None:
    cfg = _tiny_config()
    ref_model = _init_tiny_transformer(cfg, seed=11)
    sd = ref_model.state_dict()
    keys = sorted(sd)
    mid = len(keys) // 2
    shard0, shard1 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({k: sd[k] for k in keys[:mid]}, str(tmp_path / shard0))
    save_file({k: sd[k] for k in keys[mid:]}, str(tmp_path / shard1))
    weight_map = {k: (shard0 if i < mid else shard1) for i, k in enumerate(keys)}
    (tmp_path / INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    loaded = load_magi2_transformer(cfg, tmp_path, device="cpu")
    for name, ref_tensor in sd.items():
        torch.testing.assert_close(loaded.state_dict()[name], ref_tensor, atol=0.0, rtol=0.0)

    # Missing tensor must fail loudly.
    bad_map = dict(weight_map)
    bad_map.pop("post_adapter.final_linear_video.weight")
    bad_dir = tmp_path / "missing"
    bad_dir.mkdir()
    (bad_dir / INDEX_FILE).write_text(json.dumps({"weight_map": bad_map}), encoding="utf-8")
    with pytest.raises(KeyError, match="missing"):
        load_magi2_transformer(cfg, bad_dir, device="cpu")

    # Verify EP head slicing with non-divisible head count (3 heads over 2 ranks -> padded to 4 heads).
    moe_cfg = Magi2MoEConfig(
        num_experts=4,
        top_k=2,
        num_heads=3,
        moe_layers=(0,),
        expert_intermediate_size=8,
        shared_expert_intermediate_size=8,
        modality_specific_expert_intermediate_size=8,
        split_merge_intermediate_size=24,
    )
    moe_r1 = MultiHeadMoE(24, moe_cfg, world_size_override=2, rank_override=1)
    assert moe_r1.padded_heads == 4 and moe_r1.local_heads == 2 and moe_r1.head_start == 2

    class _DummyModel(nn.Module):
        def __init__(self, moe: MultiHeadMoE) -> None:
            super().__init__()
            self.block = nn.Module()
            self.block.moe_mlp = moe

    full_gate_up = torch.arange(3 * 4 * 16 * 8, dtype=torch.bfloat16).reshape(3 * 4, 16, 8)
    full_router = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(3 * 4, 8)
    ep_file = tmp_path / "ep.safetensors"
    save_file(
        {
            "block.moe_mlp.W_gate_up": full_gate_up,
            "block.moe_mlp.router.weight": full_router,
        },
        str(ep_file),
    )
    from safetensors import safe_open

    dummy: Any = _DummyModel(moe_r1)
    with safe_open(str(ep_file), framework="pt") as handle:
        sliced_gate_up = _read_tensor(handle, dummy, "block.moe_mlp.W_gate_up", moe_r1.W_gate_up)
        sliced_router = _read_tensor(handle, dummy, "block.moe_mlp.router.weight", moe_r1.router.weight)

    assert sliced_gate_up.shape == (8, 16, 8)
    torch.testing.assert_close(sliced_gate_up[:4], full_gate_up[8:12], atol=0.0, rtol=0.0)
    assert torch.equal(sliced_gate_up[4:], torch.zeros_like(sliced_gate_up[4:]))
    assert sliced_router.shape == (16, 8)
    torch.testing.assert_close(sliced_router[:12], full_router, atol=0.0, rtol=0.0)
    assert torch.equal(sliced_router[12:], torch.zeros_like(sliced_router[12:]))


# ---------------------------------------------------------------------------
# 4. Representations, geometry & references
# ---------------------------------------------------------------------------


def test_geometry_latent_lengths_and_reference_preprocessing(tmp_path: Path) -> None:
    assert MAGI2_SIZES["720p"]["16:9"] == (1280, 720)
    assert MAGI2_SIZES["540p"]["16:9"] == (896, 512)
    assert tail_frames(25.0) == 1
    assert tail_frames(12.5) == 0
    assert latent_lengths(10.0, 25.0, 4) == (63, 431)
    assert latent_lengths(10.0, 12.5, 4) == (32, 431)

    w, h = area_resize(1920, 1080, 896 * 512)
    assert w % 16 == 0 and h % 16 == 0 and w * h <= 896 * 512

    img_path = tmp_path / "ref.png"
    Image.new("RGB", (300, 180), color=(20, 120, 220)).save(img_path)
    arr = prepare_reference_image(img_path)
    assert arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-1] == 3 and arr.dtype == np.uint8
    assert arr.shape[1] % 16 == 0 and arr.shape[2] % 16 == 0

    cropped = resizecrop(Image.new("RGB", (400, 400)), 512, 896)
    assert math.isclose(cropped.size[0] / cropped.size[1], 896 / 512, rel_tol=0.02)

    groups = parse_groups([{"image_path": str(img_path)}])
    images, videos, audios, parents = split_groups(groups)
    assert images == [str(img_path)] and videos == [] and audios == [] and parents == []

    with pytest.raises(ValueError, match="expected an image"):
        parse_groups([{"image_path": "a.png", "audio_path": "b.wav"}])
    with pytest.raises(ValueError, match="at most 50"):
        parse_groups([{"image_path": f"{i}.png"} for i in range(51)])


def test_magi2_sequence_with_references_packs_4axis_coords() -> None:
    refs = Magi2References(
        audios=[torch.randn(5, 64), torch.randn(3, 64)],
        images=[torch.randn(48, 1, 2, 2)],
        videos=[torch.randn(48, 2, 2, 2)],
        audio_parents=[-1, 0],
    )
    seq = Magi2Sequence(
        Magi2DataProxyConfig(),
        grid=(2, 2, 2),
        fps=25.0,
        stride=4,
        audio_len=4,
        text=torch.randn(3, 32, dtype=torch.bfloat16),
        refs=refs,
        device="cpu",
    )
    expected_valid = 8 + 4 + 3 + 5 + 3 + 4 + 8
    assert seq.valid == expected_valid
    assert seq.coords.shape == (seq.total, 10)
    assert seq.modality.shape == (seq.total,)
    assert int((seq.modality == VIDEO).sum()) == 8 + 4 + 8
    assert int((seq.modality == AUDIO).sum()) == 4 + 5 + 3
    assert int((seq.modality == TEXT).sum()) == 3 + (seq.total - seq.valid)


# ---------------------------------------------------------------------------
# 5. Autoencoders (εar-VAE, Wan2.2 VAE decode, TurboVAED safetensors, MediaDecoder)
# ---------------------------------------------------------------------------


def test_ear_vae_roundtrip_and_normalized_wrapper(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tiny_vae = EAR_VAE(
        channels=4,
        latent_dim=64,
        c_mults=(1, 2),
        strides=(2, 2),
        transformer_depth=1,
        transformer_dim_heads=32,
    ).eval()
    wave = torch.randn(1, 2, 32)
    with torch.no_grad():
        lat = tiny_vae.encode(wave)
        recon = tiny_vae.decode(lat)
    assert lat.shape == (1, 64, 8)
    assert recon.shape == (1, 2, 32)
    assert torch.isfinite(recon).all()

    mean = torch.linspace(-0.5, 0.5, 64)
    std = torch.linspace(0.5, 1.5, 64)
    wrapper = Magi2EarAudioVAE(tiny_vae, mean, std, device="cpu")
    norm_lat = wrapper.encode(wave[0])
    assert norm_lat.shape == (8, 64)
    decoded = wrapper.decode(norm_lat)
    assert decoded.shape == (2, 32)
    torch.testing.assert_close(decoded, recon[0], atol=1e-5, rtol=1e-5)

    # Verify full 44.1kHz config meta shapes (1024x compression ratio).
    with torch.device("meta"):
        full_ear = EAR_VAE()
    assert full_ear.downsampling_ratio == 1024
    assert full_ear.latent_dim == 64


def test_wan22_vae_decode_and_turbo_vaed_safetensors_loading(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tiny_wan = WanVAE_(
        dim=8,
        dec_dim=8,
        z_dim=4,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temporal_downsample=[True],
    ).eval()
    z = torch.randn(1, 4, 2, 4, 4)
    with torch.no_grad():
        out = tiny_wan.decode(z, [0.0, 1.0])
    assert out.shape == (1, 3, 3, 16, 16)
    assert torch.isfinite(out).all()

    # Tiny TurboVAED safetensors save & load.
    turbo_cfg = {
        "out_channels": 3,
        "latent_channels": 48,
        "decoder_block_out_channels": [16, 16],
        "decoder_layers_per_block": [1, 1, 1],
        "decoder_spatio_temporal_scaling": [False, False],
        "patch_size": 2,
        "patch_size_t": 1,
        "decoder_causal": False,
        "decoder_is_dw_conv": [False, False, False],
        "decoder_spatio_only": [False, False],
        "first_chunk_size": 2,
        "step_size": 2,
        "spatial_compression_ratio": 16,
        "temporal_compression_ratio": 4,
        "use_unpatchify": True,
    }
    turbo_dir = tmp_path / "turbo_vae"
    turbo_dir.mkdir()
    (turbo_dir / "config.json").write_text(json.dumps(turbo_cfg), encoding="utf-8")
    tiny_turbo = cast(TurboVAED, TurboVAED.from_config(turbo_cfg)).eval()
    save_file(tiny_turbo.state_dict(), str(turbo_dir / "model.safetensors"))

    reloaded = load_turbo_vaed_safetensors(turbo_dir, device="cpu", weight_dtype=torch.float32)
    with torch.no_grad():
        dec = reloaded.decode(torch.randn(1, 48, 2, 4, 4))
    assert dec.shape == (1, 3, 2, 8, 8)
    assert torch.isfinite(dec).all()


# ---------------------------------------------------------------------------
# 6. Prompt enhancement & Qwen3.5 joint text encoder
# ---------------------------------------------------------------------------


def test_pe_markdown_and_prompt_enhancer_t2v_and_i2v(tmp_path: Path) -> None:
    md = render_markdown(
        {
            "global_layer": {
                "context": "Line1\nLine2",
                "tags": ["a", "b"],
                "empty": "",
                "items": [{"id": "s1", "nested": {"x": 1}}],
            }
        }
    )
    assert "# global_layer" in md
    assert "context:Line1\\nLine2" in md
    assert "tags:a | b" in md
    assert "empty" not in md
    assert "### items1" in md

    class _StubLLM(LLMClient):
        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload
            self.calls: list[dict[str, Any]] = []

        def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            self.calls.append({"messages": messages, "kwargs": kwargs})
            return json.dumps(self.payload)

    t2v_llm = _StubLLM({"global_layer": {"context": "snowy forest"}, "dynamic_layer": {"timeline_segments": []}})
    enhancer = PromptEnhancer(t2v_llm)
    t2v_md = enhancer.enhance("a red fox in snow")
    assert "context:snowy forest" in t2v_md
    assert "a red fox in snow" in t2v_llm.calls[0]["messages"][0]["content"][0]["text"]

    img_path = tmp_path / "first.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_path)
    i2v_llm = _StubLLM(
        {
            "global_caption": {"core_caption": "fox walking"},
            "reference_bank": [],
            "shot_timeline": [],
            "audio_event_timeline": [],
            "visible_text": [],
            "generation_requirements": [],
        }
    )
    i2v_md = PromptEnhancer(i2v_llm).enhance("fox walks", image=img_path)
    assert "core_caption:fox walking" in i2v_md
    assert len(i2v_llm.calls[0]["messages"][0]["content"]) == 2
    assert i2v_llm.calls[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_qwen35_joint_text_encoder_tail_retokenization_and_suffix_extraction() -> None:
    class _FakeTokenizer:
        _vocab = {
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            USER_PROMPT_LABEL: 3,
            "\n": 4,
            "hello": 5,
            "world": 6,
            "prefix": 7,
        }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text in self._vocab:
                return [self._vocab[text]]
            return [self._vocab.get(tok, 9) for tok in text.split()]

        def convert_tokens_to_ids(self, token: str) -> int:
            return self._vocab[token]

    class _FakeProcessor:
        def __init__(self) -> None:
            self.tokenizer = _FakeTokenizer()
            self.last_messages: Any = None

        def apply_chat_template(self, messages, **kwargs):
            del kwargs
            self.last_messages = messages
            # Simulate merged "\nhello world" as token 99 before tail rebuild.
            ids = torch.tensor([[1, 7, 3, 99, 2]], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": torch.zeros_like(ids),
            }

    class _FakeQwenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(128, 16)

        def get_input_embeddings(self):
            return self.emb

        def compute_3d_position_ids(self, input_ids, **kwargs):
            del kwargs
            return torch.arange(input_ids.shape[1], device=input_ids.device)[None, None].expand(3, 1, -1)

        def forward(self, inputs_embeds, position_ids, attention_mask, use_cache, output_hidden_states):
            del position_ids, attention_mask, use_cache
            assert output_hidden_states == [61]
            # 3 trailing hidden states so hidden_states[-3] is the selected layer.
            h = inputs_embeds + 1.0
            return SimpleNamespace(hidden_states=[h, h * 2.0, h * 3.0])

    processor = _FakeProcessor()
    encoder = Magi2JointTextEncoder.from_components(
        model=_FakeQwenModel(),
        processor=processor,
        device="cpu",
        offload=True,
    )
    feat = encoder.encode("hello world", groups=[{"audio_path": "clip.wav"}])
    # Prompt "hello world" has 2 tokens after rebuilt "\n" delimiter + trailing <|im_end|> = 3 tokens.
    assert feat.shape == (3, 16)
    assert feat.dtype == torch.bfloat16
    assert feat.device.type == "cpu"
    content_texts = [item["text"] for item in processor.last_messages[0]["content"] if item["type"] == "text"]
    assert content_texts[0] == RULES
    assert AUDIO_PLACEHOLDER in content_texts


# ---------------------------------------------------------------------------
# 7. Initializer, Scheduler, Recipe Registry & End-to-End Parity
# ---------------------------------------------------------------------------


def test_magi2_noise_and_scheduler_match_upstream_formulas() -> None:
    n1 = sample_magi2_noise((1, 48, 2, 2, 2), seed=42, stream="base_video", device="cpu")
    n2 = sample_magi2_noise((1, 48, 2, 2, 2), seed=42, stream="base_video", device="cpu")
    na = sample_magi2_noise((1, 48, 2, 2, 2), seed=42, stream="base_audio", device="cpu")
    torch.testing.assert_close(n1, n2, atol=0.0, rtol=0.0)
    assert not torch.allclose(n1, na)

    scheduler = Magi2FlowEulerScheduler(video_shift=7.0, audio_shift=3.0)
    steps = scheduler.schedule_modalities(
        SamplingConfig(num_inference_steps=16, guidance_scale=1.0, seed=42),
        states={},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert len(steps) == 16
    base = torch.linspace(1.0, 0.0, 17, dtype=torch.float32)
    expected_v = shift_magi2_timestep(base, 7.0)
    expected_a = shift_magi2_timestep(base, 3.0)
    for i, step in enumerate(steps):
        torch.testing.assert_close(step.timesteps["video"], expected_v[i], atol=0.0, rtol=0.0)
        torch.testing.assert_close(step.next_timesteps["video"], expected_v[i + 1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(step.timesteps["audio"], expected_a[i], atol=0.0, rtol=0.0)
        torch.testing.assert_close(step.next_timesteps["audio"], expected_a[i + 1], atol=0.0, rtol=0.0)
        assert step.guidance_scales == {"video": 1.0, "audio": 1.0}


def test_magi2_recipe_registration_and_geometry_resolution() -> None:
    registry = default_native_diffusion_registry()
    for key in ("magi2", "magi-2", "sand-ai/MAGI-2"):
        recipe = registry.resolve(key)
        assert recipe.model_id == "magi2"
        assert recipe.execution.strategy == "joint-multimodal"
        assert set(recipe.checkpoints) == {
            "dit",
            "audio-latent-stats",
            "turbo-vae",
            "text-encoder",
            "video-vae",
            "audio-vae",
        }

    req = DiffusionRequest(
        prompt="a fox",
        height=720,
        width=1280,
        num_frames=250,
        inputs={"resolution": "540p", "aspect_ratio": "9:16", "fps": 12.5, "seconds": 10.0},
    )
    geom = resolve_magi2_geometry(req)
    assert (geom.width, geom.height) == (512, 896)
    assert geom.video_shape == (1, 48, 32, 56, 32)
    assert geom.audio_shape == (1, 431, 64)
    assert geom.tail_frames == 0


def test_joint_multimodal_runner_matches_upstream_denoise_loop_bit_for_bit() -> None:
    """Verify JointMultiModalDiffusionRunner reproduces upstream T2V, I2V, and R2V denoising exactly."""
    cfg = _tiny_config()
    model = _init_tiny_transformer(cfg, seed=7)
    text_feat = torch.randn(4, cfg.text_in_channels, dtype=torch.bfloat16)

    class _StubTextEncoder:
        def encode(self, prompt: str, groups: list[dict[str, str]] | None = None) -> torch.Tensor:
            del prompt, groups
            return text_feat

    class _StubVideoDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            b, _, t, h, w = z.shape
            return torch.zeros(b, 3, (t - 1) * 4 + 1, h * 16, w * 16, device=z.device)

    class _StubAudioVAE:
        sample_rate = 44100

        def decode(self, latents: torch.Tensor) -> torch.Tensor:
            b, a, _ = latents.shape
            return torch.zeros(b, 2, a * 1024, device=latents.device)

    denoiser = Magi2Denoiser(model)
    conditioner = Magi2Conditioner(text_encoder=_StubTextEncoder())
    initializer = Magi2LatentInitializer()
    scheduler = Magi2FlowEulerScheduler(video_shift=7.0, audio_shift=3.0)
    decoder = Magi2MediaDecoder(
        turbo_vae=cast(Any, _StubVideoDecoder()),
        audio_vae=cast(Any, _StubAudioVAE()),
        video_decoder="turbo",
        device="cpu",
    )
    runner = JointMultiModalDiffusionRunner(
        model_id="magi2",
        components=JointMultiModalComponents(
            denoiser=denoiser,
            conditioner=conditioner,
            latent_initializer=initializer,
            scheduler=scheduler,
            decoder=decoder,
        ),
        device="cpu",
        dtype=torch.bfloat16,
    )

    # --- 1. T2V bit-for-bit parity against upstream Euler loop ---
    steps = 3
    t2v_req = DiffusionRequest(
        prompt="a red fox",
        height=32,
        width=32,
        num_frames=6,
        sampling=SamplingConfig(num_inference_steps=steps, guidance_scale=1.0, seed=42),
        inputs={"fps": 25.0},
    )
    t2v_out = runner.run(t2v_req)
    assert denoiser._sequence_cache == {}
    # 6 frames @ 25fps -> 2 video latents -> 5 decoded + 1 tail frame = 6 frames.
    assert t2v_out.sample.shape == (1, 3, 6, 32, 32)
    t2v_audio = t2v_out.artifacts["audio"]
    assert isinstance(t2v_audio, torch.Tensor)
    assert t2v_audio.shape == (1, 2, 11 * 1024)
    assert t2v_out.artifacts["audio_sampling_rate"] == 44100

    # Reference upstream denoise loop.
    ref_video = sample_magi2_noise((1, 48, 2, 2, 2), seed=42, stream="base_video", device="cpu")[0]
    ref_audio = sample_magi2_noise((1, 11, 64), seed=42, stream="base_audio", device="cpu")[0]
    ref_seq = Magi2Sequence(
        Magi2DataProxyConfig(),
        grid=(2, 2, 2),
        fps=25.0,
        stride=4,
        audio_len=11,
        text=text_feat,
        refs=Magi2References(),
        device="cpu",
    )
    sched = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    v_ts, a_ts = shift_magi2_timestep(sched, 7.0), shift_magi2_timestep(sched, 3.0)
    for i in range(steps):
        vv, va = ref_seq.forward(model, ref_video, v_ts[i].repeat(2), ref_audio, audio_t=float(a_ts[i]))
        ref_video = ref_video - vv * (v_ts[i] - v_ts[i + 1])
        ref_audio = ref_audio - va * (a_ts[i] - a_ts[i + 1])

    t2v_v_lat = t2v_out.artifacts["video_latents"]
    t2v_a_lat = t2v_out.artifacts["audio_latents"]
    assert isinstance(t2v_v_lat, torch.Tensor) and isinstance(t2v_a_lat, torch.Tensor)
    torch.testing.assert_close(t2v_v_lat[0], ref_video, atol=0.0, rtol=0.0)
    torch.testing.assert_close(t2v_a_lat[0], ref_audio, atol=0.0, rtol=0.0)

    # --- 2. I2V bit-for-bit parity (first frame held clean at t=0) ---
    first_frame = torch.randn(48, 1, 2, 2)
    i2v_req = DiffusionRequest(
        prompt="a fox walks",
        height=32,
        width=32,
        num_frames=6,
        sampling=SamplingConfig(num_inference_steps=steps, guidance_scale=1.0, seed=42),
        inputs={"fps": 25.0, "image": first_frame},
    )
    i2v_out = runner.run(i2v_req)
    i2v_v_lat = i2v_out.artifacts["video_latents"]
    i2v_a_lat = i2v_out.artifacts["audio_latents"]
    assert isinstance(i2v_v_lat, torch.Tensor) and isinstance(i2v_a_lat, torch.Tensor)
    torch.testing.assert_close(i2v_v_lat[0, :, :1], first_frame, atol=0.0, rtol=0.0)

    ref_video_i2v = sample_magi2_noise((1, 48, 2, 2, 2), seed=42, stream="base_video", device="cpu")[0]
    ref_audio_i2v = sample_magi2_noise((1, 11, 64), seed=42, stream="base_audio", device="cpu")[0]
    for i in range(steps):
        ref_video_i2v = torch.cat([first_frame, ref_video_i2v[:, 1:]], dim=1)
        vt = v_ts[i].repeat(2)
        vt[0] = 0.0
        vv, va = ref_seq.forward(model, ref_video_i2v, vt, ref_audio_i2v, audio_t=float(a_ts[i]))
        ref_video_i2v = torch.cat([first_frame, (ref_video_i2v - vv * (v_ts[i] - v_ts[i + 1]))[:, 1:]], dim=1)
        ref_audio_i2v = ref_audio_i2v - va * (a_ts[i] - a_ts[i + 1])

    torch.testing.assert_close(i2v_v_lat[0], ref_video_i2v, atol=0.0, rtol=0.0)
    torch.testing.assert_close(i2v_a_lat[0], ref_audio_i2v, atol=0.0, rtol=0.0)

    # --- 3. R2V run with pre-encoded reference media ---
    refs = Magi2References(
        audios=[torch.randn(3, 64)],
        images=[torch.randn(48, 1, 2, 2)],
        videos=[torch.randn(48, 2, 2, 2)],
        audio_parents=[0],
    )
    r2v_req = DiffusionRequest(
        prompt="ref_1 walks in ref_2",
        height=32,
        width=32,
        num_frames=6,
        sampling=SamplingConfig(num_inference_steps=2, guidance_scale=1.0, seed=42),
        inputs={"fps": 25.0, "references": refs, "return_latents": True},
    )
    r2v_out = runner.run(r2v_req)
    assert r2v_out.sample.shape == (1, 48, 2, 2, 2)
    assert torch.isfinite(r2v_out.sample).all()
    assert denoiser._sequence_cache == {}


def test_build_magi2_denoiser_reads_checkpoint_config_json(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from worldfoundry.base_models.diffusion_model.components import ComponentBuildContext, ComponentKey, ComponentKind
    from worldfoundry.base_models.diffusion_model.loaders import CheckpointSpec
    from worldfoundry.base_models.diffusion_model.models.denoisers.magi2 import build_magi2_denoiser
    from worldfoundry.base_models.diffusion_model.optimizations import RuntimePolicy
    from worldfoundry.base_models.diffusion_model.recipes.magi2 import magi2_recipe

    recipe = magi2_recipe()
    assert "config.json" in recipe.checkpoints["dit"].allow_patterns
    assert "*.jinja" in recipe.checkpoints["text-encoder"].allow_patterns

    cfg = _tiny_config()
    model = Magi2Transformer(cfg)
    for param in model.parameters():
        nn.init.normal_(param, std=0.02)

    ckpt_dir = tmp_path / "tiny_magi2"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "num_layers": cfg.num_layers,
                "hidden_size": cfg.hidden_size,
                "head_dim": cfg.head_dim,
                "num_heads_q": cfg.num_heads_q,
                "num_heads_kv": cfg.num_heads_kv,
                "video_in_channels": cfg.video_in_channels,
                "audio_in_channels": cfg.audio_in_channels,
                "text_in_channels": cfg.text_in_channels,
                "intermediate_size": cfg.intermediate_size,
                "mm_layers": list(cfg.mm_layers),
                "use_multimodal_rope": cfg.use_multimodal_rope,
                "mhc_config": {"num_stream": cfg.mhc_config.num_stream},
                "moe_config": {
                    "num_experts": cfg.moe_config.num_experts,
                    "top_k": cfg.moe_config.top_k,
                    "route_scale": cfg.moe_config.route_scale,
                    "num_heads": cfg.moe_config.num_heads,
                    "moe_layers": list(cfg.moe_config.moe_layers),
                    "expert_intermediate_size": cfg.moe_config.expert_intermediate_size,
                    "shared_expert_intermediate_size": cfg.moe_config.shared_expert_intermediate_size,
                    "modality_specific_expert_intermediate_size": (
                        cfg.moe_config.modality_specific_expert_intermediate_size
                    ),
                    "split_merge_intermediate_size": cfg.moe_config.split_merge_intermediate_size,
                },
            }
        ),
        encoding="utf-8",
    )
    shard = ckpt_dir / "model-00001-of-00001.safetensors"
    save_file(model.state_dict(), str(shard))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard.name for k in model.state_dict()}}),
        encoding="utf-8",
    )

    ctx = ComponentBuildContext(
        model_id="magi2",
        key=ComponentKey(ComponentKind.DENOISER),
        policy=RuntimePolicy(device=torch.device("cpu"), dtype=torch.float32),
        checkpoints={"weights": CheckpointSpec(str(ckpt_dir))},
        component_options={},
        recipe_options={},
    )
    denoiser = build_magi2_denoiser(ctx)
    assert denoiser.model.config.num_layers == cfg.num_layers
    assert denoiser.model.config.hidden_size == cfg.hidden_size

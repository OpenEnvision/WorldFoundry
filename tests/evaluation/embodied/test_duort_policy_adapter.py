# SPDX-FileCopyrightText: Copyright (c) 2026 WorldFoundry contributors
# SPDX-License-Identifier: Apache-2.0

"""Weight-free unit contracts for the optional DuoRT embodied policy adapter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import worldfoundry.evals.tasks.embodied.adapters.duort_adapter as duort_mod
import worldfoundry.evals.tasks.embodied.rollout_runner as rollout_runner_mod
from worldfoundry.evals.api import GenerationRequest
from worldfoundry.evals.tasks.embodied.adapters import (
    CallableRuntimePolicyAdapter,
    DuoRTPolicyAdapter,
    PipelineSynthesisPolicyAdapter,
)
from worldfoundry.evals.tasks.embodied.policy_adapter import EmbodiedPolicyAdapter, build_policy_adapter
from worldfoundry.evals.tasks.embodied.rollout_runner import EmbodiedClosedLoopRunner
from worldfoundry.evals.tasks.embodied.simulators import registry as sim_registry
from worldfoundry.evals.tasks.embodied.simulators import specs

pytestmark = pytest.mark.unit


class _ArrayTensor:
    """Minimal NumPy-backed tensor double for weight-free CPU tests without PyTorch."""

    def __init__(self, values: Any) -> None:
        self._arr = np.asarray(values, dtype=np.float32)

    def __getitem__(self, item: Any) -> _ArrayTensor:
        return _ArrayTensor(self._arr[item])

    def detach(self) -> _ArrayTensor:
        return self

    def cpu(self) -> _ArrayTensor:
        return self

    def tolist(self) -> Any:
        return self._arr.tolist()


def _install_fake_duort(
    monkeypatch: pytest.MonkeyPatch,
    *,
    video_modality_keys: tuple[str, ...] = (),
    camera_keys: tuple[str, ...] = ("observation.images.image", "observation.images.image2"),
    slow_state_input: bool = False,
    discrete_state_input: bool = False,
    accepts_slow_state: bool = True,
    fast_obs_is_noise: bool = True,
    horizon_steps: int = 4,
    out_action_dim: int = 7,
    action_gripper_range: tuple[float, float] | None = None,
    prompt_capacity: int = 112,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "engine_kwargs": None,
        "set_prompt_calls": [],
        "infer_chunk_calls": [],
        "preprocess_inputs": [],
        "stopped": 0,
        "refresh_slow": True,
    }

    class _FakeProcessor:
        def __init__(self, resolved_embodiment: str | None) -> None:
            self.video_modality_keys = video_modality_keys
            self.camera_keys = camera_keys
            self.slow_state_input = slow_state_input
            self.discrete_state_input = discrete_state_input
            self.max_action_horizon = horizon_steps
            self.default_action_horizon = horizon_steps
            self.out_action_dim = out_action_dim
            self.action_gripper_range = action_gripper_range
            self.embodiment_tag = (
                "libero_sim"
                if (resolved_embodiment or "").upper() == "LIBERO_PANDA"
                else (resolved_embodiment or "test_embodiment")
            )

        def model_init_kwargs(self) -> dict[str, Any]:
            return {"embodiment_tag": self.embodiment_tag}

        def prompt_capacity_for(self, instruction: str) -> int:
            state["prompt_capacity_input"] = instruction
            return prompt_capacity

        def preprocess_observation(
            self,
            obs: dict[str, Any],
            *,
            slow_obs_shape: tuple[int, ...],
            fast_obs_shape: tuple[int, ...],
            fast_obs_is_noise: bool,
        ) -> Any:
            del fast_obs_shape
            state["preprocess_inputs"].append({"obs": dict(obs), "slow_obs_shape": slow_obs_shape})
            images = obs.get("images")
            top_cams = [k for k in obs if k.startswith("observation/")]
            has_cam = (isinstance(images, dict) and len(images) > 0) or len(top_cams) >= 2
            slow_obs = _ArrayTensor([1.0]) if (len(slow_obs_shape) == 4 and has_cam) else None
            if len(slow_obs_shape) == 4 and len(top_cams) == 1:
                raise ValueError("Partial top-level camera keys leaked into extract_camera_tensor")
            raw_state = obs.get("observation/state", obs.get("state"))
            norm_state = None if raw_state is None else _ArrayTensor(raw_state)
            fast_obs = None if fast_obs_is_noise else norm_state
            return SimpleNamespace(
                slow_obs=slow_obs,
                fast_obs=fast_obs,
                norm_state=norm_state,
                prompt=obs.get("prompt"),
                context={},
            )

        def postprocess_actions(
            self,
            chunk: _ArrayTensor,
            *,
            horizon: int,
            context: dict[str, Any],
        ) -> _ArrayTensor:
            del context
            return chunk[:horizon]

    class _FakeEngine:
        def __init__(self, checkpoint: str, **kwargs: Any) -> None:
            state["checkpoint"] = checkpoint
            state["engine_kwargs"] = kwargs
            self.slow_obs_shape = (2, 3, 32, 32)
            self.fast_obs_shape = (horizon_steps, out_action_dim)
            self.horizon_steps = horizon_steps
            self.action_dim = out_action_dim
            self.deployment = SimpleNamespace(
                fast_obs_is_noise=fast_obs_is_noise,
                slow_replicas=[[SimpleNamespace(accepts_slow_state=accepts_slow_state)]],
            )
            self._call_idx = 0

        def should_refresh_slow(self, stream_id: int) -> bool:
            assert stream_id == 0
            return bool(state["refresh_slow"])

        def set_prompt(self, prompt: str, **kwargs: Any) -> None:
            state["set_prompt_calls"].append({"prompt": prompt, **kwargs})

        def infer_chunk(
            self,
            slow_obs: Any,
            fast_obs: Any,
            *,
            stream_id: int,
            wait_slow: bool,
            cpu: bool,
        ) -> _ArrayTensor:
            self._call_idx += 1
            state["infer_chunk_calls"].append(
                {
                    "has_slow": slow_obs is not None,
                    "has_fast": fast_obs is not None,
                    "stream_id": stream_id,
                    "wait_slow": wait_slow,
                    "cpu": cpu,
                }
            )
            base = float(self._call_idx * 10)
            rows = [[base + float(step_i)] + [0.0] * (out_action_dim - 2) + [1.0] for step_i in range(horizon_steps)]
            return _ArrayTensor(rows)

        def stop(self) -> None:
            state["stopped"] += 1

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_capability=lambda idx: (8, 9),
        )
    )

    def _build_processor(ckpt: str, embodiment_tag: str | None = None) -> _FakeProcessor:
        state["processor_checkpoint"] = ckpt
        state["embodiment_tag"] = embodiment_tag
        return _FakeProcessor(embodiment_tag)

    fake_registry = SimpleNamespace(build_processor=_build_processor)
    monkeypatch.setattr(duort_mod, "_load_duort_modules", lambda: (fake_torch, _FakeEngine, fake_registry))
    return state


@pytest.mark.parametrize("model_id", ["openpi", "gr00t", "lingbot-vla-v2", "smolvla"])
def test_build_policy_adapter_dispatches_duort_without_changing_defaults(model_id: str) -> None:
    duort_adapter = build_policy_adapter(
        model_id,
        {"runtime_backend": "duort", "checkpoint_ref": "lerobot/smolvla_base"},
    )
    assert isinstance(duort_adapter, DuoRTPolicyAdapter)
    assert isinstance(duort_adapter, EmbodiedPolicyAdapter)
    assert duort_adapter.model_id == model_id

    default_adapter = build_policy_adapter(model_id, {})
    assert not isinstance(default_adapter, DuoRTPolicyAdapter)
    if model_id in {"lingbot-vla-v2", "smolvla"}:
        assert isinstance(default_adapter, CallableRuntimePolicyAdapter)
    else:
        assert isinstance(default_adapter, PipelineSynthesisPolicyAdapter)


def test_duort_adapter_validates_inputs_upfront() -> None:
    with pytest.raises(ValueError, match="non-empty model_id"):
        DuoRTPolicyAdapter("", {"checkpoint_ref": "lerobot/smolvla_base"})
    with pytest.raises(ValueError, match="CUDA device"):
        DuoRTPolicyAdapter("smolvla", {"device": "cpu"})
    with pytest.raises(TypeError, match="replan_steps"):
        DuoRTPolicyAdapter("smolvla", {"replan_steps": True})
    with pytest.raises(TypeError, match="action_dim"):
        DuoRTPolicyAdapter("smolvla", {"action_dim": False})
    with pytest.raises(TypeError, match="num_cameras"):
        DuoRTPolicyAdapter("smolvla", {"num_cameras": True})
    with pytest.raises(ValueError, match="num_streams"):
        DuoRTPolicyAdapter("smolvla", {"num_streams": 2})
    with pytest.raises(ValueError, match="fast_precision"):
        DuoRTPolicyAdapter("smolvla", {"fast_precision": "int4"})
    with pytest.raises(TypeError, match="camera_mapping"):
        DuoRTPolicyAdapter("smolvla", {"camera_mapping": ["bad"]})


def test_duort_adapter_resolves_default_gr00t_variant_and_ignores_auxiliary_backbones(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hfd_root = tmp_path / "hfd"
    # Stage an auxiliary backbone with weights and an incomplete policy cache dir (config.json only).
    backbone_dir = hfd_root / "Qwen--Qwen3-VL-4B-Instruct"
    backbone_dir.mkdir(parents=True)
    (backbone_dir / "model.safetensors").write_bytes(b"stub")

    incomplete_gr00t = hfd_root / "nvidia--GR00T-N1.7-LIBERO" / "libero_10"
    incomplete_gr00t.mkdir(parents=True)
    (incomplete_gr00t / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("WORLDFOUNDRY_HFD_ROOT", str(hfd_root))
    monkeypatch.setattr(duort_mod, "resolve_local_hf_model_path", lambda repo_id: hfd_root / repo_id.replace("/", "--"))

    state = _install_fake_duort(monkeypatch, video_modality_keys=("image", "wrist"))
    gr00t_adapter = build_policy_adapter("gr00t", {"runtime_backend": "duort", "hf_models_root": str(hfd_root)})
    obs = {
        "images": {
            "agentview": np.zeros((8, 8, 3), dtype=np.uint8),
            "wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        },
        "states": np.zeros((8,), dtype=np.float32),
    }
    gr00t_adapter.predict(obs, "pick up the bowl")
    assert state["checkpoint"] == "nvidia/GR00T-N1.7-LIBERO:libero_10"
    assert state["embodiment_tag"] == "LIBERO_PANDA"
    assert state["engine_kwargs"]["prompt"] == "pick up the bowl"
    gr00t_adapter.cleanup()

    # Shardless model.safetensors.index.json and orphan shard files must NOT be treated as complete local weights.
    (incomplete_gr00t / "model.safetensors.index.json").write_text(
        '{"weight_map": {"w": "model-00001-of-00001.safetensors"}}',
        encoding="utf-8",
    )
    (incomplete_gr00t / "model-00001-of-00003.safetensors").write_bytes(b"partial")
    shardless_state = _install_fake_duort(monkeypatch, video_modality_keys=("image", "wrist"))
    shardless_gr00t = build_policy_adapter(
        "gr00t",
        {"runtime_backend": "duort", "variant": "libero_object", "hf_models_root": str(hfd_root)},
    )
    first_libero_act = _install_fake_duort(
        monkeypatch,
        video_modality_keys=("image", "wrist"),
        action_gripper_range=(0.0, 1.0),
    )
    del shardless_state
    act_out = shardless_gr00t.predict(obs, "pick up the alphabet soup")
    assert first_libero_act["checkpoint"] == "nvidia/GR00T-N1.7-LIBERO:libero_object"
    assert first_libero_act["embodiment_tag"] == "LIBERO_PANDA"
    # RLDS LIBERO gripper [0, 1] (1.0=open) is mapped to close-positive [-1, 1] (-1.0=open).
    assert act_out["actions"][6] == -1.0
    shardless_gr00t.cleanup()

    # Explicit non-LIBERO gr00t checkpoint must not inherit default_variant=libero_10 or LIBERO_PANDA.
    non_libero_state = _install_fake_duort(monkeypatch, video_modality_keys=("ego_view",))
    non_libero_gr00t = build_policy_adapter(
        "gr00t",
        {"runtime_backend": "duort", "checkpoint_ref": "nvidia/GR00T-N1.5-3B"},
    )
    non_libero_gr00t.predict(
        {"images": {"ego_view": np.zeros((8, 8, 3), dtype=np.uint8)}, "states": np.zeros((8,), dtype=np.float32)},
        "reach target",
    )
    assert non_libero_state["checkpoint"] == "nvidia/GR00T-N1.5-3B"
    assert non_libero_state["embodiment_tag"] is None
    non_libero_gr00t.cleanup()

    # Once real weights are present under <hfd_root>/nvidia--GR00T-N1.7-LIBERO/libero_10, use local dir.
    (incomplete_gr00t / "model.safetensors.index.json").unlink()
    (incomplete_gr00t / "model-00001-of-00003.safetensors").unlink()
    (incomplete_gr00t / "model.safetensors").write_bytes(b"stub")
    local_state = _install_fake_duort(monkeypatch, video_modality_keys=("image", "wrist"))
    local_gr00t = build_policy_adapter("gr00t", {"runtime_backend": "duort", "hf_models_root": str(hfd_root)})
    local_gr00t.predict(obs, "place the bowl")
    assert local_state["checkpoint"] == str(incomplete_gr00t.resolve())
    local_gr00t.cleanup()

    # Auxiliary Qwen3-VL backbone must never shadow lingbot-vla-v2's policy checkpoint_ref.
    lingbot_state = _install_fake_duort(monkeypatch)
    lingbot_adapter = build_policy_adapter(
        "lingbot-vla-v2",
        {"runtime_backend": "duort", "hf_models_root": str(hfd_root)},
    )
    lingbot_adapter.predict(obs, "move object")
    assert lingbot_state["checkpoint"] == "robbyant/lingbot-vla-v2-6b"
    lingbot_adapter.cleanup()


def test_duort_adapter_resolves_checkpoints_and_cleans_up_on_geometry_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    local_ckpt = tmp_path / "ckpt"
    local_ckpt.mkdir()
    state = _install_fake_duort(monkeypatch, horizon_steps=4, out_action_dim=7)

    bad_adapter = DuoRTPolicyAdapter(
        "smolvla",
        {"checkpoint_path": str(local_ckpt), "action_dim": 16},
    )
    with pytest.raises(ValueError, match="action_dim=16 exceeds model maximum 7"):
        bad_adapter.predict(
            {"images": {"agentview": np.zeros((8, 8, 3), dtype=np.uint8)}, "states": [0.0] * 8},
            "pick up mug",
        )
    assert state["stopped"] == 1

    missing_adapter = DuoRTPolicyAdapter("smolvla", {"checkpoint_path": str(tmp_path / "missing")})
    with pytest.raises(FileNotFoundError):
        missing_adapter.predict(
            {"images": {"agentview": np.zeros((8, 8, 3), dtype=np.uint8)}, "states": [0.0] * 8},
            "pick up mug",
        )


def test_duort_adapter_aligns_libero_and_robotwin_cameras_and_buffers_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_duort(
        monkeypatch,
        video_modality_keys=("image", "wrist"),
        camera_keys=(),
        slow_state_input=True,
        discrete_state_input=True,
        accepts_slow_state=False,
        horizon_steps=4,
        out_action_dim=7,
    )
    adapter = DuoRTPolicyAdapter(
        "openpi",
        {
            "checkpoint_ref": "lerobot/pi05_base",
            "replan_steps": 2,
            "fast_precision": "auto",
        },
    )
    obs = {
        "images": {
            "agentview": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist": np.ones((16, 16, 3), dtype=np.uint8),
        },
        "states": np.ones((8,), dtype=np.float32),
        "language": np.zeros((16,), dtype=np.float32),
    }

    first = adapter.predict(obs, "pick up the bowl")
    second = adapter.predict(obs, "pick up the bowl")
    third = adapter.predict(obs, "pick up the bowl")

    assert first == {"actions": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}
    assert second == {"actions": [11.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}
    assert third == {"actions": [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}
    assert len(state["infer_chunk_calls"]) == 2
    assert state["engine_kwargs"]["fast_precision"] == "fp8"
    assert state["engine_kwargs"]["step_dt_ms"] == 50.0
    assert state["engine_kwargs"]["model_kwargs"]["prompt_len"] == 256
    assert sorted(state["preprocess_inputs"][0]["obs"]["images"].keys()) == ["image", "wrist"]
    assert "language" not in state["preprocess_inputs"][0]["obs"]
    assert state["set_prompt_calls"][0]["prompt"] == "pick up the bowl"
    assert state["set_prompt_calls"][0]["state"] is not None

    # num_cameras=2 on a 3-camera checkpoint aligns MolmoSpaces/ManiSkill cameras and floors prompt_len at 128.
    two_cam_state = _install_fake_duort(
        monkeypatch,
        camera_keys=("camera1", "camera2", "camera3"),
        accepts_slow_state=False,
        horizon_steps=2,
        out_action_dim=7,
    )
    two_cam_adapter = DuoRTPolicyAdapter(
        "smolvla",
        {
            "checkpoint_ref": "lerobot/smolvla_base",
            "num_cameras": 2,
            "fast_rate_hz": 10.0,
            "async_slow": True,
            "prompt": "close the drawer",
        },
    )
    two_cam_state["refresh_slow"] = False
    two_cam_adapter.predict(
        {
            "images": {
                "hand_camera": np.full((8, 8, 3), 9, dtype=np.uint8),
                "exo_camera_1": np.full((8, 8, 3), 4, dtype=np.uint8),
            },
            "observation/exterior_image_1_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation/wrist_image_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "states": np.zeros((8,), dtype=np.float32),
        },
        "",
    )
    two_cam_adapter.predict(
        {
            "observation/exterior_image_1_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation/wrist_image_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "states": np.zeros((8,), dtype=np.float32),
        },
        "",
    )
    aligned_two = two_cam_state["preprocess_inputs"][0]["obs"]["images"]
    assert sorted(aligned_two.keys()) == ["camera1", "camera2"]
    assert int(aligned_two["camera1"][0, 0, 0]) == 4
    assert int(aligned_two["camera2"][0, 0, 0]) == 9
    assert two_cam_state["preprocess_inputs"][1]["slow_obs_shape"] == ()
    assert two_cam_state["engine_kwargs"]["step_dt_ms"] == 100.0
    assert two_cam_state["engine_kwargs"]["model_kwargs"]["prompt_len"] == 128
    assert two_cam_state["engine_kwargs"]["prompt"] == "close the drawer"
    assert len(two_cam_state["set_prompt_calls"]) == 0
    two_cam_adapter.cleanup()

    with pytest.raises(ValueError, match="proprioceptive state"):
        adapter.start_episode()
        adapter.predict(
            {
                "images": {
                    "agentview": np.zeros((16, 16, 3), dtype=np.uint8),
                    "wrist": np.zeros((16, 16, 3), dtype=np.uint8),
                }
            },
            "pick up the bowl",
        )

    adapter.cleanup()
    assert state["stopped"] == 1


def test_duort_adapter_async_streaming_and_closed_loop_rollout_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_duort(
        monkeypatch,
        camera_keys=(
            "camera_top",
            "camera_wrist_left",
            "camera_wrist_right",
        ),
        horizon_steps=4,
        out_action_dim=7,
    )
    state["refresh_slow"] = False
    adapter = DuoRTPolicyAdapter(
        "lingbot-vla-v2",
        {
            "checkpoint_ref": "robbyant/lingbot-vla-v2-6b",
            "async_slow": True,
        },
    )

    class _ThreeStepBenchmark:
        def __init__(self, *, suite: str = "suite", seed: int = 0) -> None:
            self.suite = suite
            self.seed = seed
            self.steps = 0
            self.actions: list[list[float]] = []

        def get_tasks(self) -> tuple[dict[str, Any], ...]:
            return ({"name": "stack blocks", "suite": self.suite, "task_id": 0},)

        def reset(self, task: dict[str, Any]) -> dict[str, Any]:
            del task
            self.steps = 0
            return {}

        def make_obs(self, raw_obs: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
            del raw_obs
            return {
                "images": {
                    "head_camera": np.full((8, 8, 3), 1, dtype=np.uint8),
                    "left_camera": np.full((8, 8, 3), 2, dtype=np.uint8),
                    "right_camera": np.full((8, 8, 3), 3, dtype=np.uint8),
                },
                "joint_state": np.zeros((14,), dtype=np.float32),
                "task_description": task["name"],
            }

        def step(self, action: dict[str, Any]) -> Any:
            self.actions.append(list(action["actions"]))
            self.steps += 1
            return SimpleNamespace(obs={})

        def check_done(self, step_result: Any) -> bool:
            del step_result
            return self.steps >= 3

        def get_step_result(self, step_result: Any) -> dict[str, Any]:
            del step_result
            return {"success": True, "steps": self.steps}

        def get_metadata(self) -> dict[str, Any]:
            return {"max_steps": 5}

        def get_action_spec(self) -> dict[str, Any]:
            return {
                "position": specs.POSITION_DELTA,
                "rotation": specs.ROTATION_AA,
                "gripper": specs.GRIPPER_CLOSE_POS,
            }

        def get_observation_spec(self) -> dict[str, Any]:
            return {"agentview": specs.IMAGE_RGB, "language": specs.LANGUAGE}

        def cleanup(self) -> None:
            return None

    entry = sim_registry.SimulatorEntry("fake_duort", "tests.fake_duort", "_ThreeStepBenchmark")
    monkeypatch.setattr(
        rollout_runner_mod,
        "get_simulator_entry",
        lambda benchmark_id: entry if benchmark_id == "fake_duort" else None,
    )
    monkeypatch.setattr(rollout_runner_mod, "resolve_simulator_class", lambda benchmark_id: _ThreeStepBenchmark)

    runner = EmbodiedClosedLoopRunner("lingbot-vla-v2", "fake_duort", policy_runner=adapter)
    result = runner.generate([GenerationRequest(sample_id="ep-0", task_name="suite/task_000")])[0]
    runner.cleanup()

    assert result.status == "success"
    assert result.metadata["steps_run"] == 3
    assert [call["wait_slow"] for call in state["infer_chunk_calls"]] == [True, False, False]
    assert [call["has_slow"] for call in state["infer_chunk_calls"]] == [True, False, False]
    assert state["engine_kwargs"]["prompt"] == "stack blocks"
    first_images = state["preprocess_inputs"][0]["obs"]["images"]
    assert sorted(first_images.keys()) == [
        "camera_top",
        "camera_wrist_left",
        "camera_wrist_right",
    ]
    assert int(first_images["camera_top"][0, 0, 0]) == 1
    assert int(first_images["camera_wrist_left"][0, 0, 0]) == 2
    assert int(first_images["camera_wrist_right"][0, 0, 0]) == 3
    assert "images" not in state["preprocess_inputs"][1]["obs"]
    assert state["preprocess_inputs"][1]["slow_obs_shape"] == ()
    assert state["stopped"] == 1

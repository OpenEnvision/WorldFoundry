# SPDX-FileCopyrightText: Copyright (c) 2026 WorldFoundry contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional DuoRT embodied policy adapter for closed-loop evaluation and serving."""

from __future__ import annotations

import collections
import importlib
import json
import math
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from worldfoundry.core.io.paths import project_root, resolve_local_hf_model_path, resolve_worldfoundry_path
from worldfoundry.evals.tasks.embodied.adapters.runtime_bridge import normalize_model_id
from worldfoundry.evals.tasks.embodied.adapters.runtime_policy_adapters import load_vla_runtime_config
from worldfoundry.evals.tasks.embodied.policy_adapter import (
    default_delta_pose_action_spec,
    default_rgb_language_observation_spec,
)
from worldfoundry.evals.tasks.embodied.simulators.specs import DimSpec
from worldfoundry.synthesis.action_generation.runtime_config import variant_defaults
from worldfoundry.zoo.runtime.profiles import load_runtime_profile

_PRIMARY_CAMERA_TOKENS = (
    "agentview",
    "base_0_rgb",
    "base_camera",
    "cam_head",
    "cam_high",
    "camera1",
    "camera_top",
    "ego_view",
    "exo_camera",
    "exo_camera_1",
    "exterior_image_1_left",
    "front",
    "head_camera",
    "image",
    "image0",
    "primary",
    "static",
    "top",
    "top_camera",
)
_LEFT_WRIST_CAMERA_TOKENS = (
    "cam_left_wrist",
    "camera2",
    "camera_wrist_left",
    "eye_in_hand",
    "gripper",
    "hand_camera",
    "image1",
    "image2",
    "left_camera",
    "left_wrist",
    "left_wrist_0_rgb",
    "wrist",
    "wrist_0_rgb",
    "wrist_camera",
    "wrist_image",
    "wrist_image_left",
)
_RIGHT_WRIST_CAMERA_TOKENS = (
    "cam_low",
    "cam_right_wrist",
    "camera3",
    "camera_wrist_right",
    "image3",
    "low_camera",
    "right_camera",
    "right_wrist",
    "right_wrist_0_rgb",
    "wrist_image_right",
)
_STATE_FALLBACK_KEYS = (
    "observation.state",
    "states",
    "joint_state",
    "proprio",
    "robot_state",
    "controller_states",
)
_AUXILIARY_ROLE_TOKENS = ("backbone", "tokenizer", "reasoner")


def _parse_bool(value: Any, *, name: str, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {value!r}")


def _parse_optional_positive_int(value: Any, *, name: str) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer, not bool")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed}")
    return parsed


def _parse_positive_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive number, not bool")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return parsed


def _looks_like_hf_repo_id(value: str) -> bool:
    text = value.strip()
    if not text or text.startswith(("/", "./", "../", "~", "$")) or "://" in text:
        return False
    repo_part = text.split(":", 1)[0]
    owner, sep, repo = repo_part.partition("/")
    if not sep or not owner or not repo or "/" in repo:
        return False
    allowed = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    return all(ch in allowed for ch in owner) and all(ch in allowed for ch in repo)


def _expand_local_path(raw: str | Path) -> Path:
    path = resolve_worldfoundry_path(str(raw))
    if not path.is_absolute():
        path = project_root() / path
    return path.resolve()


def _has_local_weights(path: Path) -> bool:
    if not path.is_dir():
        return False
    params_dir = path / "params"
    if (params_dir / "_METADATA").is_file() and (params_dir / "manifest.ocdbt").is_file():
        return True
    if not (path / "config.json").is_file():
        return False
    if (path / "model.safetensors").is_file():
        return True
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            payload = json.loads(index_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if isinstance(weight_map, Mapping) and weight_map:
            shards = {str(shard) for shard in weight_map.values() if shard}
            return bool(shards) and all((path / shard).is_file() for shard in shards)
    return False


def _is_unsupported_legacy_n1_dir(path: Path) -> bool:
    config_file = path / "config.json"
    if not config_file.is_file():
        return False
    try:
        payload = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("model_type") == "gr00t_n1"


def _is_auxiliary_profile_entry(item: Mapping[str, Any]) -> bool:
    role = str(item.get("role") or "").lower()
    if any(token in role for token in _AUXILIARY_ROLE_TOKENS):
        return True
    repo_id = str(item.get("repo_id") or item.get("checkpoint_ref") or "").strip().lower()
    return repo_id == "nvidia/gr00t-n1-2b"


def _entry_matches_variant(item: Mapping[str, Any], variant: str) -> bool:
    variant_low = variant.strip().lower()
    if not variant_low:
        return False
    role = str(item.get("role") or "").lower()
    if variant_low in role:
        return True
    for key in ("repo_id", "checkpoint_ref", "checkpoint_repo_id", "hf_repo_id", "local_dir", "path"):
        raw = str(item.get(key) or "").lower()
        if variant_low in raw or ("-libero" in raw and variant_low.startswith("libero_")):
            return True
    return False


def _resolve_repo_or_cached_path(repo_ref: str) -> str:
    text = repo_ref.strip()
    repo_part, sep, subpath = text.partition(":")
    try:
        local_root = resolve_local_hf_model_path(repo_part)
    except FileNotFoundError:
        return text
    candidate = local_root / subpath.strip("/") if sep and subpath.strip("/") else local_root
    if _has_local_weights(candidate) and not _is_unsupported_legacy_n1_dir(candidate):
        return str(candidate)
    return text


def _short_camera_name(key: str) -> str:
    return key.strip().split(".")[-1].split("/")[-1].lower()


def _camera_role(key: str) -> int | None:
    short = _short_camera_name(key)
    if short in _RIGHT_WRIST_CAMERA_TOKENS or (
        "right" in short and ("wrist" in short or "camera" in short or "cam" in short)
    ):
        return 2
    if short in _LEFT_WRIST_CAMERA_TOKENS or any(
        tok in short for tok in ("wrist", "eye_in_hand", "left_camera", "hand", "gripper")
    ):
        return 1
    if short in _PRIMARY_CAMERA_TOKENS or any(
        tok in short for tok in ("agentview", "head", "front", "top", "exo", "exterior")
    ):
        return 0
    return None


def _load_duort_modules() -> tuple[Any, Any, Any]:
    torch_mod = importlib.import_module("torch")
    duort_mod = importlib.import_module("duort")
    duort_models_mod = importlib.import_module("duort.models")
    return torch_mod, duort_mod.Engine, duort_models_mod.ModelRegistry


class DuoRTPolicyAdapter:
    """Wrap DuoRT's dual-system CUDA-Graph engine behind ``EmbodiedPolicyAdapter``."""

    def __init__(self, model_id: str, parameters: Mapping[str, Any] | None = None) -> None:
        normalized = normalize_model_id(model_id)
        if not normalized:
            raise ValueError("DuoRTPolicyAdapter requires a non-empty model_id")
        self.model_id = normalized
        self.parameters = dict(parameters or {})

        raw_device = str(self.parameters.get("device") or "cuda").strip()
        if raw_device != "cuda" and not raw_device.startswith("cuda:"):
            raise ValueError(f"{self.model_id} DuoRT runtime requires a CUDA device, got {raw_device!r}")
        if raw_device.startswith("cuda:"):
            idx_text = raw_device.partition(":")[2]
            if not idx_text.isdigit():
                raise ValueError(f"{self.model_id} invalid CUDA device index in {raw_device!r}")
            self._explicit_gpu_index: int | None = int(idx_text)
        else:
            self._explicit_gpu_index = None
        self.device = raw_device

        self._requested_replan_steps = _parse_optional_positive_int(
            self.parameters.get("replan_steps"),
            name="replan_steps",
        )
        self._requested_horizon = _parse_optional_positive_int(
            self.parameters.get("action_horizon"),
            name="action_horizon",
        )
        self._requested_action_dim = _parse_optional_positive_int(
            self.parameters.get("action_dim"),
            name="action_dim",
        )
        self._requested_num_cameras = _parse_optional_positive_int(
            self.parameters.get("num_cameras"),
            name="num_cameras",
        )
        self._requested_prompt_len = _parse_optional_positive_int(
            self.parameters.get("prompt_len"),
            name="prompt_len",
        )
        requested_streams = _parse_optional_positive_int(self.parameters.get("num_streams"), name="num_streams")
        if requested_streams is not None and requested_streams != 1:
            raise ValueError("DuoRTPolicyAdapter executes a single stream per adapter instance (num_streams=1)")

        precision = str(self.parameters.get("fast_precision") or "bf16").strip().lower()
        if precision not in {"bf16", "fp8", "auto"}:
            raise ValueError(f"fast_precision must be 'bf16', 'fp8', or 'auto', got {precision!r}")
        self._fast_precision = precision

        self._async_slow = _parse_bool(self.parameters.get("async_slow"), name="async_slow", default=False)
        self._compile_fast = _parse_bool(self.parameters.get("compile_fast"), name="compile_fast", default=False)
        default_slice_ms = 4.0 if self._async_slow else 50.0
        raw_slice_ms = self.parameters.get("max_slice_ms")
        self._max_slice_ms = (
            default_slice_ms if raw_slice_ms in (None, "") else _parse_positive_float(raw_slice_ms, name="max_slice_ms")
        )
        self._slow_rate_hz = _parse_positive_float(self.parameters.get("slow_rate_hz", 5.0), name="slow_rate_hz")
        self._fast_rate_hz = _parse_positive_float(self.parameters.get("fast_rate_hz", 20.0), name="fast_rate_hz")

        camera_mapping = self.parameters.get("camera_mapping")
        if camera_mapping is not None and not isinstance(camera_mapping, Mapping):
            raise TypeError("camera_mapping must be a mapping from DuoRT camera keys to observation image keys")
        self._camera_mapping: dict[str, str] | None = (
            {str(k): str(v) for k, v in camera_mapping.items()} if isinstance(camera_mapping, Mapping) else None
        )

        self._lock = threading.Lock()
        self._engine: Any = None
        self._processor: Any = None
        self._expected_cameras: tuple[str, ...] = ()
        self._fast_obs_is_noise = True
        self._accepts_slow_state = False
        self._invert_rlds_libero_gripper = False
        self._chunk_horizon = 1
        self._replan_steps = 1
        self._action_dim = 7
        self._action_queue: collections.deque[list[float]] = collections.deque()
        self._needs_slow_sync = True
        self._last_raw_prompt = ""
        self._last_eff_prompt = ""

    def _resolve_prompt(self, obs: Mapping[str, Any], instruction: str) -> str:
        raw_lang = obs.get("language")
        lang_text = raw_lang if isinstance(raw_lang, str) else None
        for candidate in (
            instruction,
            obs.get("task_description"),
            obs.get("language_instruction"),
            lang_text,
            obs.get("prompt"),
            self.parameters.get("task_instruction"),
            self.parameters.get("prompt"),
        ):
            if candidate not in (None, ""):
                text = str(candidate)
                if text:
                    return text
        return "do task"

    def _resolve_runtime_settings(self) -> tuple[str, str | None]:
        runtime_cfg = load_vla_runtime_config(self.model_id)
        explicit_variant = str(self.parameters.get("variant") or self.parameters.get("variant_id") or "").strip()
        has_explicit_ckpt = any(
            self.parameters.get(key) not in (None, "")
            for key in (
                "checkpoint_path",
                "checkpoint_dir",
                "ckpt_path",
                "pretrained_model_path",
                "checkpoint_ref",
                "checkpoint_repo_id",
                "repo_id",
                "hf_repo_id",
            )
        )
        variant = (
            explicit_variant
            if (explicit_variant or has_explicit_ckpt)
            else str(runtime_cfg.get("default_variant") or "").strip()
        )
        variant_cfg = variant_defaults(runtime_cfg, variant) if variant else {}
        merged_cfg = {**runtime_cfg, **variant_cfg}

        raw_embodiment = (
            self.parameters.get("embodiment_tag")
            if self.parameters.get("embodiment_tag") not in (None, "")
            else merged_cfg.get("embodiment_tag")
        )
        embodiment_tag = str(raw_embodiment).strip() if raw_embodiment not in (None, "") else None

        def _finalize(resolved_ckpt: str) -> tuple[str, str | None]:
            eff_tag = embodiment_tag
            is_libero = variant.lower().startswith("libero_") or "libero" in resolved_ckpt.lower()
            if eff_tag is None and self.model_id == "gr00t" and is_libero:
                eff_tag = "LIBERO_PANDA"
            return resolved_ckpt, eff_tag

        for key in ("checkpoint_path", "checkpoint_dir", "ckpt_path", "pretrained_model_path"):
            raw = self.parameters.get(key)
            if raw in (None, ""):
                continue
            text = str(raw).strip()
            if _looks_like_hf_repo_id(text) and not Path(text).exists():
                return _finalize(_resolve_repo_or_cached_path(text))
            resolved = _expand_local_path(text)
            if not resolved.exists():
                raise FileNotFoundError(f"{self.model_id} checkpoint path does not exist: {resolved}")
            if variant and (resolved / variant).is_dir() and not _has_local_weights(resolved):
                return _finalize(str((resolved / variant).resolve()))
            return _finalize(str(resolved))

        for key in ("checkpoint_ref", "checkpoint_repo_id", "repo_id", "hf_repo_id"):
            raw = self.parameters.get(key)
            if raw not in (None, ""):
                return _finalize(_resolve_repo_or_cached_path(str(raw)))

        cfg_path = merged_cfg.get("checkpoint_path") or merged_cfg.get("checkpoint_dir")
        if cfg_path not in (None, "") and "://" not in str(cfg_path):
            candidate = _expand_local_path(str(cfg_path))
            if variant and _has_local_weights(candidate / variant):
                return _finalize(str((candidate / variant).resolve()))
            if _has_local_weights(candidate) and not _is_unsupported_legacy_n1_dir(candidate):
                return _finalize(str(candidate))

        try:
            profile = load_runtime_profile(
                self.model_id,
                manifest_path=self.parameters.get("manifest_path"),
                profile_path=self.parameters.get("profile_path"),
                acquisition_root=self.parameters.get("acquisition_root"),
                hf_models_root=self.parameters.get("hf_models_root"),
            )
            policy_entries = tuple(item for item in profile.checkpoints if not _is_auxiliary_profile_entry(item))
        except KeyError:
            policy_entries = ()

        if variant:
            matched_entries = tuple(item for item in policy_entries if _entry_matches_variant(item, variant))
            ordered_entries = matched_entries if matched_entries else policy_entries
        else:
            ordered_entries = policy_entries

        for item in ordered_entries:
            for key in ("local_dir", "path", "checkpoint_path"):
                raw_local = item.get(key)
                if raw_local in (None, "") or "://" in str(raw_local):
                    continue
                candidate = _expand_local_path(str(raw_local))
                if variant and _has_local_weights(candidate / variant):
                    return _finalize(str((candidate / variant).resolve()))
                if _has_local_weights(candidate) and not _is_unsupported_legacy_n1_dir(candidate):
                    return _finalize(str(candidate))

        cfg_ref = merged_cfg.get("checkpoint_ref")
        if cfg_ref not in (None, ""):
            return _finalize(_resolve_repo_or_cached_path(str(cfg_ref)))

        for item in ordered_entries:
            role = str(item.get("role") or "").lower()
            for key in ("checkpoint_ref", "checkpoint_repo_id", "repo_id", "hf_repo_id"):
                raw_ref = item.get(key)
                if raw_ref in (None, ""):
                    continue
                ref_text = str(raw_ref).strip()
                if (
                    variant
                    and ":" not in ref_text
                    and (
                        variant.lower() in role
                        or ("-libero" in ref_text.lower() and variant.lower().startswith("libero_"))
                    )
                    and not ref_text.lower().endswith(variant.lower())
                ):
                    ref_text = f"{ref_text}:{variant}"
                return _finalize(_resolve_repo_or_cached_path(ref_text))

        raise FileNotFoundError(f"{self.model_id} DuoRT runtime requires an existing checkpoint_path or checkpoint_ref")

    def _ensure_engine(self, initial_prompt: str) -> None:
        if self._engine is not None:
            return

        checkpoint, embodiment_tag = self._resolve_runtime_settings()
        torch_mod, engine_cls, registry_cls = _load_duort_modules()
        if not torch_mod.cuda.is_available():
            raise RuntimeError(f"{self.model_id} DuoRT runtime requires CUDA, but torch.cuda.is_available() is False")

        gpu_index = (
            int(torch_mod.cuda.current_device()) if self._explicit_gpu_index is None else self._explicit_gpu_index
        )
        precision = self._fast_precision
        if precision == "auto":
            precision = "fp8" if tuple(torch_mod.cuda.get_device_capability(gpu_index)) >= (8, 9) else "bf16"

        processor = registry_cls.build_processor(
            checkpoint,
            embodiment_tag=embodiment_tag,
        )
        model_kwargs = dict(processor.model_init_kwargs())
        if self._requested_num_cameras is not None:
            model_kwargs["num_cameras"] = self._requested_num_cameras
        if self._requested_prompt_len is not None:
            model_kwargs["prompt_len"] = self._requested_prompt_len
        else:
            try:
                prompt_cap = int(processor.prompt_capacity_for(initial_prompt))
            except NotImplementedError:
                prompt_cap = 0
            discrete_state = bool(getattr(processor, "discrete_state_input", False))
            base_plen = int(getattr(processor, "base_prompt_len", 0) or 0)
            min_prompt_len = max(256 if discrete_state else 128, base_plen)
            model_kwargs.setdefault("prompt_len", max(min_prompt_len, prompt_cap))

        engine = engine_cls(
            checkpoint,
            num_streams=1,
            slow_devices=gpu_index,
            fast_devices=gpu_index,
            slow_rate_hz=self._slow_rate_hz,
            fast_rate_hz=self._fast_rate_hz,
            step_dt_ms=1000.0 / float(self._fast_rate_hz),
            max_slice_ms=self._max_slice_ms,
            fast_precision=precision,
            prompt=initial_prompt,
            compile_fast=self._compile_fast,
            model_kwargs=model_kwargs if model_kwargs else None,
            rtc_inpaint=False,
            interpolate_actions=False,
        )
        try:
            deployment = engine.deployment
            self._fast_obs_is_noise = bool(deployment.fast_obs_is_noise)
            self._accepts_slow_state = bool(
                processor.slow_state_input or deployment.slow_replicas[0][0].accepts_slow_state
            )

            video_keys = tuple(getattr(processor, "video_modality_keys", ()) or ())
            cam_keys = tuple(getattr(processor, "camera_keys", ()) or ())
            expected_cams = video_keys if video_keys else cam_keys
            if self._requested_num_cameras is not None and self._requested_num_cameras <= len(expected_cams):
                expected_cams = expected_cams[: self._requested_num_cameras]
            self._expected_cameras = expected_cams

            gripper_range = tuple(getattr(processor, "action_gripper_range", ()) or ())
            raw_benchmark = self.parameters.get("benchmark_id") or self.parameters.get("benchmark") or ""
            benchmark_name = str(raw_benchmark).strip().lower()
            raw_proc_emb = getattr(processor, "embodiment_tag", "") or embodiment_tag or ""
            proc_embodiment = str(raw_proc_emb).strip().lower()
            if gripper_range == (0.0, 1.0):
                if benchmark_name:
                    self._invert_rlds_libero_gripper = benchmark_name.startswith(("libero", "robocerebra"))
                else:
                    self._invert_rlds_libero_gripper = proc_embodiment.startswith("libero")
            else:
                self._invert_rlds_libero_gripper = False

            max_horizon = int(engine.horizon_steps)
            if processor.max_action_horizon is not None:
                max_horizon = min(max_horizon, int(processor.max_action_horizon))
            if self._requested_horizon is not None:
                if self._requested_horizon > max_horizon:
                    raise ValueError(
                        f"{self.model_id} action_horizon={self._requested_horizon} exceeds model maximum {max_horizon}"
                    )
                chunk_horizon = self._requested_horizon
            elif processor.default_action_horizon is not None:
                chunk_horizon = min(int(processor.default_action_horizon), max_horizon)
            else:
                chunk_horizon = max_horizon

            if self._requested_replan_steps is not None:
                if self._requested_replan_steps > chunk_horizon:
                    raise ValueError(
                        f"{self.model_id} replan_steps={self._requested_replan_steps} exceeds "
                        f"action_horizon={chunk_horizon}"
                    )
                replan_steps = self._requested_replan_steps
            else:
                replan_steps = 1 if self._async_slow else chunk_horizon

            max_dim = int(processor.out_action_dim) if processor.out_action_dim is not None else int(engine.action_dim)
            if self._requested_action_dim is not None:
                if self._requested_action_dim > max_dim:
                    raise ValueError(
                        f"{self.model_id} action_dim={self._requested_action_dim} exceeds model maximum {max_dim}"
                    )
                action_dim = self._requested_action_dim
            else:
                action_dim = max_dim
        except BaseException:
            engine.stop()
            raise

        self._processor = processor
        self._engine = engine
        self._chunk_horizon = chunk_horizon
        self._replan_steps = replan_steps
        self._action_dim = action_dim
        self._last_raw_prompt = initial_prompt
        self._last_eff_prompt = initial_prompt
        self._needs_slow_sync = True

    def _align_images(self, raw_images: Mapping[str, Any]) -> dict[str, Any]:
        present = {str(k): v for k, v in raw_images.items() if v is not None}
        if self._camera_mapping is not None:
            mapped: dict[str, Any] = {}
            for target_key, source_key in self._camera_mapping.items():
                if source_key not in present:
                    raise KeyError(
                        f"{self.model_id} camera_mapping source {source_key!r} not found in observation images "
                        f"{sorted(present)}"
                    )
                mapped[target_key] = present[source_key]
            return mapped

        if not self._expected_cameras:
            return present

        short_present = {_short_camera_name(k): v for k, v in present.items()}
        if all(ck in present or _short_camera_name(ck) in short_present for ck in self._expected_cameras):
            return present

        if len(present) == 1 and len(self._expected_cameras) == 1:
            return {self._expected_cameras[0]: next(iter(present.values()))}

        if len(present) == len(self._expected_cameras):
            by_role: dict[int, Any] = {}
            for key, value in present.items():
                role = _camera_role(key)
                if role is None or role in by_role:
                    return present
                by_role[role] = value
            aligned: dict[str, Any] = {}
            for expected_key in self._expected_cameras:
                role = _camera_role(expected_key)
                if role is None or role not in by_role:
                    return present
                aligned[expected_key] = by_role[role]
            return aligned

        return present

    def _prepare_observation(
        self,
        obs: Mapping[str, Any],
        prompt: str,
        *,
        include_images: bool = True,
    ) -> dict[str, Any]:
        prepared: dict[str, Any] = {}
        for key, value in obs.items():
            key_str = str(key)
            if value is None or (key_str == "language" and not isinstance(value, str)):
                continue
            if not include_images and (
                key_str in {"images", "image", "video", "slow_obs"}
                or key_str.startswith(("observation.images.", "observation/image", "observation/wrist", "video."))
            ):
                continue
            prepared[key_str] = value

        if include_images:
            raw_images = obs.get("images")
            if isinstance(raw_images, Mapping):
                prepared["images"] = self._align_images(raw_images)

        if "observation/state" not in prepared and "state" not in prepared:
            explicit_state_key = self.parameters.get("state_key")
            if explicit_state_key not in (None, ""):
                s_key = str(explicit_state_key)
                if s_key not in obs or obs[s_key] is None:
                    raise KeyError(f"{self.model_id} configured state_key {s_key!r} is missing from observation")
                prepared["state"] = obs[s_key]
            else:
                for alias in _STATE_FALLBACK_KEYS:
                    if alias in obs and obs[alias] is not None:
                        prepared["state"] = obs[alias]
                        break

        prepared["prompt"] = prompt
        return prepared

    def _reset_episode_locked(self) -> None:
        self._action_queue.clear()
        self._needs_slow_sync = True

    def start_episode(self, config: Mapping[str, Any] | None = None) -> None:
        """Reset buffered action chunk and require a synchronous Slow conditioning step."""
        del config
        with self._lock:
            self._reset_episode_locked()

    def end_episode(self, result: Mapping[str, Any] | None = None) -> None:
        """Clear episode state when a rollout finishes."""
        del result
        with self._lock:
            self._reset_episode_locked()

    def predict(self, obs: Mapping[str, Any], instruction: str) -> dict[str, Any]:
        """Return a single-step ``{"actions": [...]}`` payload for closed-loop execution."""
        with self._lock:
            raw_prompt = self._resolve_prompt(obs, instruction)
            self._ensure_engine(raw_prompt)
            assert self._engine is not None
            assert self._processor is not None

            if bool(obs.get("episode_restart", False)) or bool(obs.get("reset", False)):
                self._reset_episode_locked()

            prompt_changed = raw_prompt != self._last_raw_prompt
            if prompt_changed:
                self._action_queue.clear()

            if not self._action_queue:
                wait_slow = (not self._async_slow) or self._needs_slow_sync or prompt_changed
                will_push_slow = wait_slow or bool(self._engine.should_refresh_slow(0))

                prepared = self._prepare_observation(obs, raw_prompt, include_images=will_push_slow)
                processed = self._processor.preprocess_observation(
                    prepared,
                    slow_obs_shape=tuple(self._engine.slow_obs_shape) if will_push_slow else (),
                    fast_obs_shape=tuple(self._engine.fast_obs_shape),
                    fast_obs_is_noise=self._fast_obs_is_noise,
                )
                if will_push_slow and processed.slow_obs is None:
                    raise ValueError(f"{self.model_id} DuoRT preprocessing found no camera image in observation")
                if not self._fast_obs_is_noise and processed.fast_obs is None:
                    raise ValueError(
                        f"{self.model_id} DuoRT preprocessing found no proprioceptive state in observation"
                    )
                if will_push_slow and self._accepts_slow_state and processed.norm_state is None:
                    raise ValueError(
                        f"{self.model_id} DuoRT preprocessing found no proprioceptive state in observation"
                    )

                eff_prompt = str(processed.prompt) if processed.prompt not in (None, "") else raw_prompt
                if will_push_slow and self._accepts_slow_state:
                    self._engine.set_prompt(eff_prompt, state=processed.norm_state, stream_id=0)
                    self._last_raw_prompt = raw_prompt
                    self._last_eff_prompt = eff_prompt
                elif prompt_changed or eff_prompt != self._last_eff_prompt:
                    self._engine.set_prompt(eff_prompt, stream_id=0)
                    self._last_raw_prompt = raw_prompt
                    self._last_eff_prompt = eff_prompt

                chunk = self._engine.infer_chunk(
                    processed.slow_obs if will_push_slow else None,
                    processed.fast_obs,
                    stream_id=0,
                    wait_slow=wait_slow,
                    cpu=True,
                )
                self._needs_slow_sync = False

                decoded = self._processor.postprocess_actions(
                    chunk,
                    horizon=self._chunk_horizon,
                    context=processed.context,
                )
                sliced = decoded[: self._replan_steps, : self._action_dim].detach().cpu().tolist()
                if not sliced:
                    raise RuntimeError(f"{self.model_id} DuoRT runtime produced an empty action chunk")
                for row in sliced:
                    vals = [float(item) for item in row]
                    if self._invert_rlds_libero_gripper and len(vals) == 7:
                        vals[6] = max(-1.0, min(1.0, 1.0 - 2.0 * vals[6]))
                    self._action_queue.append(vals)

            return {"actions": self._action_queue.popleft()}

    def get_action_spec(self) -> Mapping[str, DimSpec | Mapping[str, Any]]:
        return default_delta_pose_action_spec()

    def get_observation_spec(self) -> Mapping[str, DimSpec | Mapping[str, Any]]:
        return default_rgb_language_observation_spec()

    def cleanup(self) -> None:
        """Stop the underlying DuoRT engine and release CUDA Graph resources."""
        with self._lock:
            self._action_queue.clear()
            self._needs_slow_sync = True
            if self._engine is not None:
                engine = self._engine
                self._engine = None
                self._processor = None
                engine.stop()


__all__ = ["DuoRTPolicyAdapter"]

# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/model/text_encoder.py
# and conditioning logic from inference/pipeline/pipeline.py), released under the
# MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: integrated as a canonical ConditionEncoder in
# worldfoundry.base_models.diffusion_model with lazy heavy imports and optional
# rank-0 media encoding/broadcast.

"""Joint prompt and reference encoder for MAGI-2 (Qwen3.5-27B).

Reads reference images and videos alongside the prompt in one multimodal chat
message and extracts hidden states from layer 61 (``hidden_states[-3]`` of the
64 decoder layers) over the prompt suffix tokens. Audio references appear as a
text placeholder in Qwen and reach the DiT through the εar-VAE audio codec.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor

from ....components import ComponentBuildContext
from ....contracts import Conditioning, DiffusionRequest
from ....loaders import CheckpointSpec, NativeCheckpointResolver
from ....optimizations import OffloadMode
from ...autoencoders.magi2.ear_vae import Magi2EarAudioVAE
from ...autoencoders.magi2.media_codec import encode_first_frame, encode_video_frames
from ...autoencoders.magi2.video_vae import Wan2_2_VAE, get_vae2_2
from ...networks.magi2 import parallel
from ...representations.magi2.references import (
    MAX_REFERENCE_SECONDS,
    get_ffmpeg_exe,
    load_image,
    load_reference_audio,
    media_seconds,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
    video_size,
)
from ...representations.magi2.sequence import MAGI2_ASPECT_RATIOS, MAGI2_SIZES, Magi2References
from .prompt_enhancement.enhancer import enhance_prompt
from .prompt_enhancement.pe_markdown import render_markdown

# Conditioning text format, verbatim: altering or translating it changes the text features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
TRANSFORMERS_VERSION = "5.17.0"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
FEATURE_DIM = 5120


def _size_value(size: Any, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor: Any) -> tuple[list[Image.Image], float]:
    """Decode the first 30 s of ``path`` at up to 2 fps sized by Qwen's ``smart_resize``."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        f"fps={fps:.10f},scale={width}:{height}:flags=lanczos",
        "-frames:v",
        str(max_frames),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode the Qwen frames of {path}")
    frames = [
        Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)
    ]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class Magi2JointTextEncoder:
    """Qwen3.5-27B joint prompt/reference encoder for MAGI-2.

    With ``offload=True``, weights stay pinned to host tensors between calls and
    move onto ``device`` only while :meth:`encode` executes.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device | str = "cuda",
        *,
        offload: bool = True,
        strict_transformers_version: bool = True,
        local_files_only: bool = True,
    ) -> None:
        import transformers
        from transformers import AutoProcessor, Qwen3_5Model

        if strict_transformers_version and transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"the text encoder needs transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}"
            )
        resolved = str(Path(model_path).expanduser())
        processor = AutoProcessor.from_pretrained(resolved, local_files_only=local_files_only)
        model = Qwen3_5Model.from_pretrained(
            resolved,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        text_cfg: Any = model.config.text_config
        num_layers = (
            text_cfg.get("num_hidden_layers")
            if isinstance(text_cfg, dict)
            else getattr(text_cfg, "num_hidden_layers", None)
        )
        hidden_size = (
            text_cfg.get("hidden_size") if isinstance(text_cfg, dict) else getattr(text_cfg, "hidden_size", None)
        )
        if num_layers != 64 or hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        self._init_from_components(model=model, processor=processor, device=device, offload=offload)

    @classmethod
    def from_components(
        cls,
        *,
        model: Any,
        processor: Any,
        device: torch.device | str = "cpu",
        offload: bool = False,
    ) -> Magi2JointTextEncoder:
        """Construct from pre-built model and processor instances (useful for tests)."""
        instance = cls.__new__(cls)
        instance._init_from_components(model=model, processor=processor, device=device, offload=offload)
        return instance

    def _init_from_components(
        self,
        *,
        model: Any,
        processor: Any,
        device: torch.device | str,
        offload: bool,
    ) -> None:
        self.device = torch.device(device)
        self.offload = bool(offload)
        self.processor = processor
        self.model = model.eval().requires_grad_(False)
        self._host = {name: t.data for name, t in self._tensors()}
        if not self.offload:
            self.model.to(self.device)

    def _tensors(self) -> list[tuple[str, torch.Tensor]]:
        return [*self.model.named_parameters(), *self.model.named_buffers()]

    def _to_host(self) -> None:
        for name, t in self._tensors():
            t.data = self._host[name]
        if self.device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def _inputs(self, prompt: str, groups: list[dict[str, str]]) -> tuple[dict[str, Any], int]:
        """Build Qwen processor tensors for the joint message and return the first prompt token index."""
        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                from transformers.video_utils import VideoMetadata

                frames, fps = _qwen_video_frames(path, self.processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # Rebuild the tail after "User Prompt:" so "\n" and prompt are tokenized separately.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute input embeddings and 3D positions, running the vision tower one media item at a time."""
        model, ids = self.model, inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            slots = (
                (ids[0] == getattr(model.config, f"{kind}_token_id"))
                .nonzero()
                .squeeze(1)
                .split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
            )
            for pixels, grid, at in zip(
                inputs[key].split(grid_thw.prod(-1).tolist()),
                grid_thw.split(1),
                slots,
                strict=True,
            ):
                features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict[str, str]] | None = None) -> torch.Tensor:
        """Encode ``prompt`` with optional reference ``groups`` into ``[L, 5120]`` bf16 CPU features."""
        inputs, prompt_start = self._inputs(prompt, groups or [])
        inputs = {
            k: v if k.startswith("pixel_values") else v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        if self.offload:
            self.model.to(self.device)
        try:
            embeds, positions = self._embed(inputs)
            result = self.model(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_hidden_states=[FEATURE_LAYER],
            )
            feature = result.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
        finally:
            if self.offload:
                self._to_host()
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        return feature


def _maybe_render_json_prompt(prompt: str) -> tuple[str, bool]:
    """Render a structured JSON caption string to Markdown if ``prompt`` is a JSON object."""
    stripped = prompt.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return prompt, False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return prompt, False
    if isinstance(parsed, dict):
        return render_markdown(parsed), True
    return prompt, False


def _resolve_target_dimensions(request: DiffusionRequest) -> tuple[int, int]:
    resolution = request.inputs.get("resolution")
    aspect_ratio = request.inputs.get("aspect_ratio")
    if resolution is not None or aspect_ratio is not None:
        res = str(resolution or "720p")
        ratio = str(aspect_ratio or "16:9")
        if res not in MAGI2_SIZES:
            raise ValueError(f"resolution {res!r} not in {list(MAGI2_SIZES)}")
        if ratio not in MAGI2_ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {ratio!r} not in {list(MAGI2_ASPECT_RATIOS)}")
        return MAGI2_SIZES[res][ratio]
    return int(request.width), int(request.height)


class Magi2Conditioner:
    """Canonical :class:`ConditionEncoder` for MAGI-2 T2V, I2V, and R2V requests.

    On rank 0 (or single-GPU), encodes text via :class:`Magi2JointTextEncoder`,
    optionally enhances the prompt, and encodes first-frame / reference media
    through the Wan2.2 video VAE and εar-VAE audio VAE, then broadcasts the
    encoded host tensors to every rank when ``world_size > 1``.
    """

    def __init__(
        self,
        text_encoder: Any | None = None,
        *,
        video_vae: Wan2_2_VAE | None = None,
        audio_vae: Magi2EarAudioVAE | None = None,
        video_vae_loader: Callable[[], Wan2_2_VAE] | None = None,
        audio_vae_loader: Callable[[], Magi2EarAudioVAE] | None = None,
        default_enhance_prompt: bool = False,
        enhancer_fn: Callable[[str, Any], str] | None = None,
        offload_media_encoders: bool = False,
    ) -> None:
        self.text_encoder = text_encoder
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self._video_vae_loader = video_vae_loader
        self._audio_vae_loader = audio_vae_loader
        self.default_enhance_prompt = bool(default_enhance_prompt)
        self.enhancer_fn = enhancer_fn or enhance_prompt
        self.offload_media_encoders = bool(offload_media_encoders)

    def _get_video_vae(self, device: torch.device) -> Wan2_2_VAE:
        if self.video_vae is None:
            if self._video_vae_loader is None:
                raise RuntimeError("MAGI-2 video_vae is required to encode first-frame or visual references")
            self.video_vae = self._video_vae_loader()
        self.video_vae.to(device)
        return self.video_vae

    def _get_audio_vae(self) -> Magi2EarAudioVAE:
        if self.audio_vae is None:
            if self._audio_vae_loader is None:
                raise RuntimeError("MAGI-2 audio_vae is required to encode audio references")
            self.audio_vae = self._audio_vae_loader()
        return self.audio_vae

    def _release_video_vae(self, device: torch.device) -> None:
        if self.offload_media_encoders and self.video_vae is not None:
            self.video_vae.to("cpu")
            if device.type == "cuda" and torch.cuda.is_available():
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode_main_rank(self, request: DiffusionRequest, device: torch.device) -> dict[str, Any]:
        if request.batch_size != 1:
            raise ValueError(f"MAGI-2 supports batch_size=1 per request, got {request.batch_size}")
        if self.text_encoder is None:
            raise RuntimeError("MAGI-2 text_encoder is not initialized")

        raw_groups = request.inputs.get("reference_groups")
        groups = parse_groups(raw_groups) if raw_groups is not None else []
        images, videos, audios, parents = split_groups(groups)

        raw_image = request.inputs.get("image", request.inputs.get("first_frame"))
        if raw_image is not None and not isinstance(raw_image, (Tensor, str, Path, Image.Image)):
            raise TypeError(
                f"MAGI-2 first-frame image must be a Tensor, path, or PIL Image, got {type(raw_image).__name__}"
            )
        prompt, was_json = _maybe_render_json_prompt(request.prompts[0])
        should_enhance = bool(request.inputs.get("enhance_prompt", self.default_enhance_prompt))
        if should_enhance and not groups and not was_json:
            pe_image: str | Path | Image.Image | None = None if isinstance(raw_image, Tensor) else raw_image
            prompt = self.enhancer_fn(prompt, pe_image)

        text = self.text_encoder.encode(prompt, groups)

        # First-frame latent for I2V: accept pre-encoded tensor or encode image with Wan2.2 VAE.
        first_frame: Tensor | None = None
        if isinstance(raw_image, Tensor):
            first_frame = raw_image.detach().cpu()
        elif isinstance(raw_image, (str, Path, Image.Image)):
            width, height = _resolve_target_dimensions(request)
            vae = self._get_video_vae(device)
            try:
                first_frame = encode_first_frame(vae, raw_image, width, height, device).cpu()
            finally:
                self._release_video_vae(device)

        # Pre-encoded references shortcut or raw reference media encoding.
        pre_refs = request.inputs.get("references")
        if isinstance(pre_refs, Magi2References):
            return {
                "text": text,
                "first_frame": first_frame,
                "audio_parents": list(pre_refs.audio_parents),
                "ref_audios": [t.detach().cpu() for t in pre_refs.audios],
                "ref_images": [t.detach().cpu() for t in pre_refs.images],
                "ref_videos": [t.detach().cpu() for t in pre_refs.videos],
            }

        ref_images: list[Tensor] = []
        ref_videos: list[Tensor] = []
        if images or videos:
            vae = self._get_video_vae(device)
            try:
                ref_images = [encode_video_frames(vae, prepare_reference_image(p), device).cpu() for p in images]
                ref_videos = [encode_video_frames(vae, prepare_reference_video(p), device).cpu() for p in videos]
            finally:
                self._release_video_vae(device)

        ref_audios: list[Tensor] = []
        if audios:
            audio_vae = self._get_audio_vae()
            own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents, strict=True)]
            ref_audios = [
                audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track, strict=True)
            ]

        return {
            "text": text,
            "first_frame": first_frame,
            "audio_parents": parents,
            "ref_audios": ref_audios,
            "ref_images": ref_images,
            "ref_videos": ref_videos,
        }

    @torch.no_grad()
    def encode(
        self,
        request: DiffusionRequest,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Conditioning:
        del dtype
        payload = self._encode_main_rank(request, device) if parallel.is_main() else None
        payload = parallel.broadcast_object(payload)
        assert payload is not None

        refs = Magi2References(
            audios=[t.to(device) for t in payload["ref_audios"]],
            images=[t.to(device) for t in payload["ref_images"]],
            videos=[t.to(device) for t in payload["ref_videos"]],
            audio_parents=list(payload["audio_parents"]),
        )
        shared: dict[str, object] = {
            "references": refs,
        }
        if payload["first_frame"] is not None:
            shared["first_frame"] = payload["first_frame"].to(device)
        return Conditioning(
            positive={"text": payload["text"].to(device)},
            negative={},
            shared=shared,
        )

    @staticmethod
    def resolve_request(request: DiffusionRequest, conditioning: Conditioning) -> DiffusionRequest:
        """Forward encoded ``first_frame`` onto ``request.inputs`` so the initializer locks frame 0."""
        first_frame = conditioning.shared.get("first_frame")
        if first_frame is None:
            return request
        updated_inputs = dict(request.inputs)
        updated_inputs["_encoded_first_frame"] = first_frame
        return replace(request, inputs=updated_inputs)


def _resolve_qwen35_dir(checkpoint: CheckpointSpec) -> Path:
    materialized = NativeCheckpointResolver().materialize(checkpoint)
    root = materialized.root
    if (root / "config.json").is_file():
        return root
    nested = root / "text_encoder"
    if (nested / "config.json").is_file():
        return nested
    raise FileNotFoundError(f"MAGI-2 Qwen3.5 text_encoder config.json not found under {root}")


def build_magi2_conditioner(context: ComponentBuildContext) -> Magi2Conditioner:
    """Build the MAGI-2 Qwen3.5-27B joint prompt/reference conditioner on rank 0."""
    options = context.component_options
    device = context.policy.device
    offload = bool(options.get("offload", True))
    strict_version = bool(options.get("strict_transformers_version", True))
    default_enhance = bool(options.get("enhance_prompt", False))
    offload_media = bool(options.get("offload_media_encoders", context.policy.offload.mode is not OffloadMode.NONE))

    if not parallel.is_main():
        return Magi2Conditioner(
            text_encoder=None,
            default_enhance_prompt=default_enhance,
            offload_media_encoders=offload_media,
        )

    model_dir = _resolve_qwen35_dir(context.require_checkpoint("weights"))
    text_encoder = Magi2JointTextEncoder(
        model_dir,
        device=device,
        offload=offload,
        strict_transformers_version=strict_version,
        local_files_only=bool(options.get("local_files_only", True)),
    )

    video_ckpt = context.checkpoint("video_vae")
    audio_ckpt = context.checkpoint("audio_vae")
    stats_ckpt = context.checkpoint("audio_latent_stats")

    def _load_video_vae() -> Wan2_2_VAE:
        assert video_ckpt is not None
        materialized = NativeCheckpointResolver().materialize(video_ckpt)
        for path in materialized.paths:
            if path.is_file():
                return get_vae2_2(str(path), device=device, weight_dtype=torch.float32)
        candidate = materialized.root / "Wan2.2_VAE.pth"
        if candidate.is_file():
            return get_vae2_2(str(candidate), device=device, weight_dtype=torch.float32)
        raise FileNotFoundError(f"Wan2.2_VAE.pth not found under {materialized.root}")

    def _load_audio_vae() -> Magi2EarAudioVAE:
        assert audio_ckpt is not None and stats_ckpt is not None
        audio_mat = NativeCheckpointResolver().materialize(audio_ckpt)
        stats_mat = NativeCheckpointResolver().materialize(stats_ckpt)
        audio_src = audio_mat.paths[0] if audio_mat.paths and audio_mat.paths[0].is_file() else audio_mat.root
        stats_src = stats_mat.paths[0] if stats_mat.paths and stats_mat.paths[0].is_file() else stats_mat.root
        return Magi2EarAudioVAE.from_pretrained(
            audio_src,
            stats_src,
            device=device,
            offload_after_call=bool(device.type != "cpu" and offload_media),
        )

    return Magi2Conditioner(
        text_encoder=text_encoder,
        video_vae_loader=_load_video_vae if video_ckpt is not None else None,
        audio_vae_loader=_load_audio_vae if (audio_ckpt is not None and stats_ckpt is not None) else None,
        default_enhance_prompt=default_enhance,
        offload_media_encoders=offload_media,
    )


__all__ = [
    "AUDIO_PLACEHOLDER",
    "FEATURE_DIM",
    "FEATURE_LAYER",
    "MAX_PROMPT_TOKENS",
    "QWEN_MAX_VIDEO_FRAMES",
    "QWEN_VIDEO_FPS",
    "RULES",
    "TRANSFORMERS_VERSION",
    "USER_PROMPT_LABEL",
    "USER_PROMPT_MARKER",
    "Magi2Conditioner",
    "Magi2JointTextEncoder",
    "build_magi2_conditioner",
]

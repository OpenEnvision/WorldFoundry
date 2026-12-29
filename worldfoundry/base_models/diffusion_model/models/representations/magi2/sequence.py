# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/pipeline/data_proxy.py
# and geometry helpers from inference/pipeline/pipeline.py), released under the
# MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: integrated into worldfoundry.base_models.diffusion_model.

"""Token sequence packing, 4-axis multimodal coordinates, and geometry helpers for MAGI-2.

Rows layout::

    [video] [audio] [text] [ref audios] [ref images] [ref videos] [pad]

Every latent is patchified with patch size 1 so a ``[C, T, H, W]`` latent becomes
``T * H * W`` rows of ``C`` channels in ``(t, h, w)`` order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from ...networks.magi2 import parallel
from ...networks.magi2.magi2_dit import AUDIO, TEXT, VIDEO, Magi2Transformer
from .references import REFERENCE_VIDEO_FPS

# Generated (width, height) per resolution and aspect ratio.
MAGI2_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
MAGI2_ASPECT_RATIOS: tuple[str, ...] = tuple(MAGI2_SIZES["720p"])
MAGI2_FRAME_RATES: tuple[float, ...] = (25.0, 12.5)


@dataclass(frozen=True)
class Magi2DataProxyConfig:
    """Token layout and time-axis parameters matching ``configs/magi2.json``."""

    time_channel_dim: int = 64
    audio_latent_fps: float = 43.066
    time_pos_fps: float = 5.0


@dataclass
class Magi2References:
    """Reference latents of a request in slot order per kind.

    ``audio_parents[k]`` is the index of the video whose own track audio ``k`` is,
    or ``-1`` for a standalone reference audio.
    """

    audios: list[torch.Tensor] = field(default_factory=list)  # [A, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)

    def to(self, device: torch.device | str) -> Magi2References:
        """Return a copy with all reference tensors placed on ``device``."""
        return Magi2References(
            audios=[t.to(device) for t in self.audios],
            images=[t.to(device) for t in self.images],
            videos=[t.to(device) for t in self.videos],
            audio_parents=list(self.audio_parents),
        )


def _snap(frames: float) -> float:
    """Snap a frame count within ``1e-6`` of an integer to that integer."""
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame appended to a clip (1 at 25 fps, 0 at 12.5 fps)."""
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int = 4) -> tuple[int, int]:
    """Return ``(video_latent_frames, audio_latent_frames)`` for a ``seconds`` clip at ``fps``."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Center-crop ``image`` to the ``target_height:target_width`` aspect ratio."""
    w, h = image.size
    if w == target_width and h == target_height:
        return image
    if h / w > target_height / target_width:
        new_w, new_h = int(w), int(int(w) * target_height / target_width)
    else:
        new_w, new_h = int(int(h) * target_width / target_height), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """Patchify ``[C, T, H, W] -> [T * H * W, C]``."""
    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """1D sinusoidal embedding of diffusion time scaled by ``1000.0``."""
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build ``[T * H * W, 9]`` coordinates ``(t, h, w, T, H, W, ref_T, ref_H, ref_W)``."""
    t_dim, h_dim, w_dim = shape
    t = torch.arange(t_dim, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(h_dim, device=device, dtype=torch.float32),
        torch.arange(w_dim, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_dim, h_dim, w_dim, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coords; text rows sit on that axis alone when ``zero_thw=True``."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


class _Clock:
    """Positions on the shared time axis (``time_pos_fps`` units per second) of video latents and audio rows."""

    def __init__(self, cfg: Magi2DataProxyConfig, stride: int, device: torch.device | str) -> None:
        self.cfg = cfg
        self.stride = stride
        self.device = device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        """Span of ``latent_t`` latents: the first frame alone, then ``stride`` frames each."""
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, n: int) -> float:
        return n / self.cfg.audio_latent_fps if n > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: float | None = None) -> torch.Tensor:
        """First latent at 0; remaining latents at the centers of equal shares of the rest."""
        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        idx = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (idx + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, n: int, start: float, seconds: float | None = None) -> torch.Tensor:
        idx = torch.arange(n, device=self.device, dtype=torch.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / n
        return start + (idx + 0.5) * step * self.cfg.time_pos_fps


def build_multimodal_coords(
    cfg: Magi2DataProxyConfig,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_len: int,
    refs: Magi2References,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Build grouped 4-axis multimodal coordinates for generated video, audio, text, and references."""
    clock = _Clock(cfg, stride, device)
    tpf = cfg.time_pos_fps
    ref_fps = REFERENCE_VIDEO_FPS
    t_dim, h_dim, w_dim = grid
    seconds = max(clock.video_seconds(t_dim, fps), clock.audio_seconds(audio_len))
    coords: list[torch.Tensor] = []
    cursor = 0

    def add(value: torch.Tensor, group: int, *, text: bool = False) -> None:
        n = value.shape[0]
        axis = torch.arange(group, group + n, device=device) if text else torch.full((n,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=text))

    add(
        get_coords((t_dim, h_dim, w_dim), (t_dim, h_dim, w_dim), clock.video_positions(t_dim, fps, seconds), device),
        cursor,
    )
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, text=True)
        cursor += text_len + 1

    paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
    slots: list[tuple[tuple[str, int], float]] = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))

    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        n = audio.shape[0]
        add(get_coords((n, 1, 1), (n, 1, 1), clock.audio_positions(n, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps), device), group)
    return coords


class Magi2Sequence:
    """Packed static token rows, coordinates, and modalities reused across every denoising step."""

    def __init__(
        self,
        cfg: Magi2DataProxyConfig,
        *,
        grid: tuple[int, int, int],
        fps: float,
        stride: int,
        audio_len: int,
        text: torch.Tensor,
        refs: Magi2References,
        device: torch.device | str,
    ) -> None:
        self.cfg = cfg
        self.grid = grid
        self.device = torch.device(device)
        self.num_video = math.prod(grid)
        self.num_audio = audio_len
        text_len = text.shape[0]

        chunks: list[tuple[int, torch.Tensor]] = [(AUDIO, a) for a in refs.audios]
        chunks += [(VIDEO, tokens(i)) for i in refs.images]
        chunks += [(VIDEO, tokens(v)) for v in refs.videos]
        sizes = [self.num_video, self.num_audio, text_len, *(rows.shape[0] for _, rows in chunks)]
        self.valid = sum(sizes)
        ws = parallel.world_size()
        self.total = math.ceil(self.valid / ws) * ws
        pad = self.total - self.valid

        modality = [VIDEO, AUDIO, TEXT, *(m for m, _ in chunks), TEXT]
        self.modality = torch.repeat_interleave(
            torch.tensor(modality, device=self.device),
            torch.tensor([*sizes, pad], device=self.device),
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=self.device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=self.device), zero_thw=True)
        self.coords = torch.cat(
            [*build_multimodal_coords(cfg, grid, fps, stride, audio_len, text_len, refs, self.device), pad_coords]
        )

        # Static rows hold reference latents; noisy video/audio are injected per denoising step.
        self.static_x = torch.zeros(self.total, 64, device=self.device)
        start = self.num_video + self.num_audio + text_len
        for _, rows in chunks:
            self.static_x[start : start + rows.shape[0], : rows.shape[1]] = rows.float()
            start += rows.shape[0]
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])

    def forward(
        self,
        model: Magi2Transformer | Any,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict velocities for ``video [C, T, H, W]`` (per-frame ``video_t [T]``) and ``audio [A, 64]``."""
        x = self.static_x.clone()
        x[: self.num_video, : video.shape[0]] = tokens(video).float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.num_video] = video_t.float().to(self.device).repeat_interleave(self.num_video // video_t.numel())
        if self.num_audio:
            x[self.num_video : self.num_video + self.num_audio, : audio.shape[1]] = audio.float()
            raw_t[self.num_video : self.num_video + self.num_audio] = audio_t
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        time_features[self.valid :] = 0

        out = model(x, self.text, self.coords, self.modality, time_features, self.valid)
        t_dim, h_dim, w_dim = self.grid
        video_v = out[: self.num_video, : video.shape[0]].reshape(t_dim, h_dim, w_dim, -1).permute(3, 0, 1, 2)
        audio_v = out[self.num_video : self.num_video + self.num_audio]
        return video_v, audio_v


__all__ = [
    "MAGI2_ASPECT_RATIOS",
    "MAGI2_FRAME_RATES",
    "MAGI2_SIZES",
    "Magi2DataProxyConfig",
    "Magi2References",
    "Magi2Sequence",
    "build_multimodal_coords",
    "get_coords",
    "latent_lengths",
    "resizecrop",
    "sinusoidal_embedding_1d",
    "tail_frames",
    "to_4axis",
    "tokens",
]

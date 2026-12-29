# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/pipeline/references.py),
# released under the MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: integrated into worldfoundry.base_models.diffusion_model
# with lazy ffmpeg binary discovery so importing this module stays lightweight.

"""Reference media parsing, validation limits, and pixel/waveform preprocessing for MAGI-2.

A request's references are an ordered list of groups, each one of::

    {"image_path": ...}                                         # still image
    {"video_path": ...} / {"video_path": v, "audio_path": a}    # video, optional audio track
    {"audio_path": ...}                                         # standalone audio

The text encoder sees every group in this order; the DiT consumes audios, images,
and videos grouped by kind.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# Videos and every audio track keep their first 30 s.
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEOS, MAX_REFERENCE_AUDIOS = 50, 10, 10
# Each video and standalone audio runs 2-30 s, at most 60 s of either in all (with container slack).
CLIP_SECONDS, TOTAL_SECONDS, SECONDS_SLACK = (2.0, 30.0), 60.0, 0.1
# Reference videos are encoded at 12.5 fps, resized to the grid size nearest their aspect within 896x512 area.
REFERENCE_VIDEO_FPS = 12.5
REFERENCE_VIDEO_PIXELS = 896 * 512
# Reference images: fit into the nearest aspect bucket (width, height), black-padded in whole 16 px VAE cells.
IMAGE_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1200, 896),
    (896, 1200),
    (1248, 832),
    (832, 1248),
    (1360, 768),
    (768, 1360),
    (1440, 720),
    (720, 1440),
    (1568, 672),
    (1776, 592),
    (592, 1776),
    (2048, 512),
    (512, 2048),
)
PAD_CELL = 16


@functools.lru_cache(maxsize=1)
def get_ffmpeg_exe() -> str:
    """Resolve the ffmpeg executable lazily (imageio-ffmpeg -> PATH -> interpreter bin)."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidate = Path(sys.executable).parent / "ffmpeg"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError("ffmpeg executable not found; install imageio-ffmpeg or add ffmpeg to PATH")


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def parse_groups(value: Any) -> list[dict[str, str]]:
    """Parse and validate reference groups from a JSON string, file path, list, or ``None``.

    A video's audio pointing to the video file itself is dropped when the file has no
    audio stream.
    """
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        text = str(value).strip()
        if not text:
            return []
        if os.path.isfile(text):
            text = Path(text).read_text(encoding="utf-8").strip()
        value = json.loads(text) if text else []
    if not isinstance(value, list):
        raise ValueError("reference groups must be a JSON list")
    groups: list[dict[str, str]] = []
    for group in value:
        if not isinstance(group, dict):
            raise ValueError("each reference group must be an object")
        paths = {k: group[k] for k in ("image_path", "video_path", "audio_path") if group.get(k)}
        if not paths or ("image_path" in paths and len(paths) != 1):
            raise ValueError("expected an image, a video with an optional audio, or a standalone audio")
        if any(not isinstance(p, str) for p in paths.values()):
            raise ValueError("reference paths must be strings")
        video = paths.get("video_path")
        if video is not None and paths.get("audio_path") == video and not video_has_audio(video):
            del paths["audio_path"]
        groups.append(paths)
    _check_limits(groups)
    return groups


def split_groups(groups: list[dict[str, str]]) -> tuple[list[str], list[str], list[str], list[int]]:
    """Split groups into ``(images, videos, audios, parents)`` where ``parents[k]`` is the video index or ``-1``."""
    images: list[str] = []
    videos: list[str] = []
    audios: list[str] = []
    parents: list[int] = []
    for group in groups:
        if "image_path" in group:
            images.append(group["image_path"])
        elif "video_path" in group:
            videos.append(group["video_path"])
        if "audio_path" in group:
            audios.append(group["audio_path"])
            parents.append(len(videos) - 1 if "video_path" in group else -1)
    return images, videos, audios, parents


def _check_limits(groups: list[dict[str, str]]) -> None:
    images, videos, audios, parents = split_groups(groups)
    standalone = [a for a, p in zip(audios, parents, strict=True) if p == -1]
    errors = [
        f"at most {limit} reference {name}, got {len(items)}"
        for name, items, limit in (
            ("images", images, MAX_REFERENCE_IMAGES),
            ("videos", videos, MAX_REFERENCE_VIDEOS),
            ("standalone audios", standalone, MAX_REFERENCE_AUDIOS),
        )
        if len(items) > limit
    ]
    low, high = CLIP_SECONDS
    for name, paths in (("videos", videos), ("standalone audios", standalone)):
        seconds = [s for s in map(media_seconds, paths) if s is not None]
        errors += [
            f"reference {name} run {low:g}-{high:g} s each, got {s:.2f} s"
            for s in seconds
            if not low - SECONDS_SLACK <= s <= high + SECONDS_SLACK
        ]
        if sum(seconds) > TOTAL_SECONDS + SECONDS_SLACK * len(seconds):
            errors.append(f"reference {name} run at most {TOTAL_SECONDS:g} s in all, got {sum(seconds):.2f} s")
    if errors:
        raise ValueError("references exceed the limits: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# Media probing
# ---------------------------------------------------------------------------

_STREAM = re.compile(r"^\s*Stream #")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR")
_ROTATION = re.compile(
    r"display ?matrix: rotation of (-?\d+(?:\.\d+)?)|^\s*rotate\s*: (-?\d+(?:\.\d+)?)",
    re.I | re.M,
)
_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", re.M)


@functools.lru_cache(maxsize=256)
def _media_report(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    return subprocess.run(
        [get_ffmpeg_exe(), "-hide_banner", "-i", path],
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr


def media_report(path: str | Path) -> str:
    """Return ``ffmpeg -i``'s stderr report for ``path`` (cached by size and mtime)."""
    stat = os.stat(path)
    return _media_report(str(path), stat.st_size, stat.st_mtime_ns)


def media_seconds(path: str | Path) -> float | None:
    """Return container duration in seconds parsed from ``ffmpeg -i``, or ``None``."""
    match = _DURATION.search(media_report(path))
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def video_has_audio(path: str | Path) -> bool:
    """Return whether ``path`` contains an audio stream."""
    return any(_STREAM.match(line) and ": Audio:" in line for line in media_report(path).splitlines())


def video_size(path: str | Path) -> tuple[int, int]:
    """Return displayed ``(width, height)`` of the first non-cover video stream."""
    lines = media_report(path).splitlines()
    for index, line in enumerate(lines):
        if not _STREAM.match(line) or ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size is None:
            break
        width, height = int(size[1]), int(size[2])
        if (sar := _SAR.search(line)) and int(sar[1]) > 0 and int(sar[2]) > 0:
            width = round(width * int(sar[1]) / int(sar[2]))
        block = []
        for follow in lines[index + 1 :]:
            if _STREAM.match(follow) or not follow.startswith(" "):
                break
            block.append(follow)
        rotation = 0.0
        for match in _ROTATION.finditer("\n".join(block)):
            rotation = float(match[1] or match[2])
        return (height, width) if round(rotation) % 180 else (width, height)
    raise ValueError(f"cannot find the video size of {path}")


def load_image(path: str | Path | Image.Image) -> Image.Image:
    """Load an RGB PIL image with EXIF orientation applied (accepts an existing PIL Image)."""
    if isinstance(path, Image.Image):
        return ImageOps.exif_transpose(path).convert("RGB")
    with Image.open(path) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


# ---------------------------------------------------------------------------
# Pixels and waveforms
# ---------------------------------------------------------------------------


def _select_bucket(width: int, height: int) -> tuple[int, int]:
    return min(IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))


def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
    if width / height > bucket_w / bucket_h:
        return bucket_w, round(height / width * bucket_w)
    if width / height < bucket_w / bucket_h:
        return round(width / height * bucket_h), bucket_h
    return bucket_w, bucket_h


def _cell_pad(pad: int) -> int:
    return (pad + PAD_CELL // 2) // PAD_CELL * PAD_CELL


def prepare_reference_image(path: str | Path | Image.Image) -> np.ndarray:
    """Prepare ``[1, H, W, 3]`` uint8 reference image fitted into its aspect bucket with 16 px cell padding."""
    image = load_image(path)
    width, height = _select_bucket(*image.size)
    fit_w, fit_h = _contain_size(*image.size, width, height)
    pad_w, pad_h = width - fit_w, height - fit_h
    left, right = _cell_pad(pad_w // 2), _cell_pad(pad_w - pad_w // 2)
    top, bottom = _cell_pad(pad_h // 2), _cell_pad(pad_h - pad_h // 2)
    size = (width - left - right, height - top - bottom)
    if min(size) < 1:
        left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
    """Return ``(width, height)`` on a ``multiple`` grid nearest the source aspect within ``max_pixels``."""
    limit = min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise ValueError(f"source area {width * height} cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height <= limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    candidates: set[tuple[int, int]] = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if w * h <= cells:
                candidates.add((w, h))
        if w <= cells:
            candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
    for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
        if h <= cells:
            candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
    w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
    return w * multiple, h * multiple


def prepare_reference_video(path: str | Path) -> np.ndarray:
    """Decode ``[T, H, W, 3]`` uint8 frames of a reference video (<=30 s at 12.5 fps, padded to ``4k + 1``)."""
    width, height = area_resize(*video_size(path), REFERENCE_VIDEO_PIXELS)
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
        f"fps={REFERENCE_VIDEO_FPS}:start_time=0,scale={width}:{height}:flags=lanczos",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode complete frames of {path}")
    frames = np.frombuffer(stdout, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    padding = (1 - len(frames)) % 4
    if padding:
        frames = np.concatenate((frames, np.repeat(frames[-1:], padding, axis=0)))
    return frames


def load_reference_audio(path: str | Path, *, own_track: bool = False) -> np.ndarray:
    """Decode ``[2, S]`` float32 44.1 kHz stereo waveform (<=30 s, capped at -31 dB RMS)."""
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    command = [
        get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        *align,
        "-ac",
        "2",
        "-ar",
        "44100",
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    if not stdout or len(stdout) % 8:
        raise ValueError(f"{path} has no decodable audio samples")
    waveform = np.frombuffer(stdout, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(waveform).all():
        raise ValueError(f"{path} has nonfinite audio samples")
    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms:
        waveform *= min(1.0, 10 ** (-31 / 20) / rms)
    return waveform


__all__ = [
    "CLIP_SECONDS",
    "IMAGE_BUCKETS",
    "MAX_REFERENCE_AUDIOS",
    "MAX_REFERENCE_IMAGES",
    "MAX_REFERENCE_SECONDS",
    "MAX_REFERENCE_VIDEOS",
    "PAD_CELL",
    "REFERENCE_VIDEO_FPS",
    "REFERENCE_VIDEO_PIXELS",
    "SECONDS_SLACK",
    "TOTAL_SECONDS",
    "area_resize",
    "get_ffmpeg_exe",
    "load_image",
    "load_reference_audio",
    "media_report",
    "media_seconds",
    "parse_groups",
    "prepare_reference_image",
    "prepare_reference_video",
    "split_groups",
    "video_has_audio",
    "video_size",
]

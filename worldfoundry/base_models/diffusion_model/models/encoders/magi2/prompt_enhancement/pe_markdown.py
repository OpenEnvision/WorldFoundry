# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/prompt_enhancement/pe_markdown.py),
# released under the MAGI Model Community License Agreement v1.0.

"""Markdown renderer for structured JSON captions produced by MAGI-2 prompt enhancement.

Every non-empty value is kept: an object key becomes a heading (``#`` per level,
``*key*`` past level 6) or a ``key:value`` line, a list of plain values becomes
one ``key:a | b`` line, and the items of any other list become numbered
subsections (``key1``, ``key2``, ...). Inside an object, one-line fields come
before subsections. Line breaks and tabs in strings are escaped.
"""

from __future__ import annotations

import json
from typing import Any

MAX_HEADING_LEVEL = 6


def _drop_empty(value: Any) -> Any:
    """Drop null, blank strings, and empty lists/objects recursively; return ``None`` if empty."""
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, dict):
        kept = {str(k): c for k, c in ((k, _drop_empty(c)) for k, c in value.items()) if c is not None}
        return kept or None
    if isinstance(value, list):
        kept = [c for c in map(_drop_empty, value) if c is not None]
        return kept or None
    return value


def _is_plain(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def _is_one_line(value: Any) -> bool:
    return _is_plain(value) or (isinstance(value, list) and all(map(_is_plain, value)))


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return json.dumps(value, ensure_ascii=False)


def _heading(level: int, title: str) -> str:
    return f"{'#' * level} {title}" if level <= MAX_HEADING_LEVEL else f"*{title}*"


def _render(key: str | None, value: Any, level: int, lines: list[str]) -> None:
    if _is_plain(value):
        lines.append(_text(value) if key is None else f"{key}:{_text(value)}")
    elif isinstance(value, list):
        if key is not None:
            if all(map(_is_plain, value)):
                lines.append(f"{key}:" + " | ".join(map(_text, value)))
                return
            lines += [_heading(level, key), ""]
        for idx, item in enumerate(value, start=1):
            title = f"{key}{idx}" if key else f"item{idx}"
            if _is_plain(item):
                lines.append(f"{title}:{_text(item)}")
            elif isinstance(item, list):
                lines += [_heading(level + 1, title), ""]
                _render(None, item, level + 2, lines)
            else:
                lines += [_heading(level + 1, title), ""]
                _render_fields(item, level + 2, lines)
                lines.append("")
    else:
        if key is not None:
            lines += [_heading(level, key), ""]
        _render_fields(value, level + (key is not None), lines)


def _render_fields(obj: dict[str, Any], level: int, lines: list[str]) -> None:
    pairs = sorted(obj.items(), key=lambda pair: not _is_one_line(pair[1]))
    for idx, (key, child) in enumerate(pairs):
        if idx and not _is_plain(child) and lines and lines[-1] != "":
            lines.append("")
        _render(key, child, level, lines)


def render_markdown(data: Any) -> str:
    """Render JSON-like ``data`` (or a JSON string) into MAGI-2 Markdown caption format."""
    if isinstance(data, str):
        data = json.loads(data.strip())
    data = _drop_empty(data)
    if data is None:
        return ""
    lines: list[str] = []
    if isinstance(data, dict):
        for idx, (key, child) in enumerate(data.items()):
            if idx:
                lines.append("")
            _render(key, child, 1, lines)
    else:
        _render(None, data, 1, lines)

    out: list[str] = []
    blanks = 0
    for line in lines:
        blanks = blanks + 1 if line == "" else 0
        if blanks <= 1:
            out.append(line.rstrip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


__all__ = ["MAX_HEADING_LEVEL", "render_markdown"]

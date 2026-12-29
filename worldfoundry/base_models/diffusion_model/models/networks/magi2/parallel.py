# Copyright (c) 2026 SandAI. All Rights Reserved.
# Modifications Copyright (c) 2026 WorldFoundry Authors.
#
# Ported from https://github.com/SandAI-org/MAGI-2 (inference/infra/parallel.py),
# released under the MAGI Model Community License Agreement v1.0.
# Modified by WorldFoundry: integrated into worldfoundry.base_models.diffusion_model
# with explicit process-group support and CPU-safe fallback when distributed is off.

"""Single-process-group context + expert parallelism for MAGI-2.

Every rank of the world acts simultaneously as a context-parallel rank (holding
an even, contiguous slice of sequence rows and attending to a slice of heads in
Ulysses style) and an expert-parallel rank (holding a slice of MoE heads'
experts). Dense weights are replicated. When distributed is uninitialized or
``world_size == 1``, every helper collapses to a zero-overhead identity.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist


def init_distributed() -> torch.device:
    """Join the ``torchrun`` process group (if configured) and select this rank's CUDA device."""
    if "WORLD_SIZE" in os.environ and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def world_size(group: dist.ProcessGroup | None = None) -> int:
    """Return the active distributed world size (1 when distributed is not initialized)."""
    if not (dist.is_available() and dist.is_initialized()):
        return 1
    return dist.get_world_size(group=group)


def rank(group: dist.ProcessGroup | None = None) -> int:
    """Return this process's rank (0 when distributed is not initialized)."""
    if not (dist.is_available() and dist.is_initialized()):
        return 0
    return dist.get_rank(group=group)


def is_main(group: dist.ProcessGroup | None = None) -> bool:
    """Return whether this process is rank 0."""
    return rank(group=group) == 0


def barrier(group: dist.ProcessGroup | None = None) -> None:
    """Synchronize all ranks in ``group`` when ``world_size > 1``."""
    if world_size(group=group) > 1:
        dist.barrier(group=group)


def broadcast_object(obj: Any, group: dist.ProcessGroup | None = None) -> Any:
    """Broadcast ``obj`` from rank 0 to every rank."""
    if world_size(group=group) == 1:
        return obj
    box = [obj]
    src = 0 if group is None else dist.get_global_rank(group, 0)
    dist.broadcast_object_list(box, src=src, group=group)
    return box[0]


def row_range(num_rows: int, group: dist.ProcessGroup | None = None) -> tuple[int, int]:
    """Return ``[start, end)`` of this rank's contiguous share of ``num_rows``."""
    ws = world_size(group=group)
    if num_rows % ws:
        raise ValueError(f"{num_rows} rows do not split evenly over {ws} ranks")
    share = num_rows // ws
    r = rank(group=group)
    return r * share, (r + 1) * share


def gather_rows(x: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """All-gather every rank's contiguous row slice in rank order."""
    ws = world_size(group=group)
    if ws == 1:
        return x
    out = x.new_empty(ws * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


def seq_to_head(x: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """All-to-all ``[s, H, ...] -> [ws * s, H // ws, ...]``."""
    ws = world_size(group=group)
    if ws == 1:
        return x
    s, h = x.shape[0], x.shape[1] // ws
    send = x.reshape(s, ws, h, *x.shape[2:]).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.reshape(ws * s, h, *x.shape[2:])


def head_to_seq(x: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Inverse of :func:`seq_to_head`: ``[ws * s, h, ...] -> [s, ws * h, ...]``."""
    ws = world_size(group=group)
    if ws == 1:
        return x
    s = x.shape[0] // ws
    send = x.reshape(ws, s, *x.shape[1:]).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.transpose(0, 1).reshape(s, ws * x.shape[1], *x.shape[2:])


__all__ = [
    "barrier",
    "broadcast_object",
    "gather_rows",
    "head_to_seq",
    "init_distributed",
    "is_main",
    "rank",
    "row_range",
    "seq_to_head",
    "world_size",
]

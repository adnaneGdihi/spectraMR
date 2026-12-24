"""The parameter order of ZeRO-1/2's flat buffer: the alignment reorder and the resume guard.

ZeRO-1/2 packs each optimizer param group back to back into one flat buffer and
re-points every parameter at a view of it, so a parameter's address is the byte
sum of those before it. One ``(1,)``-shaped parameter (an ``IdentityAtInitAttention``
gamma) shifts every later view to a 4-byte boundary, and cuDNN's benchmarked fp32
1x1 kernels on sm_70 then fault with ``misaligned address``.

The order is also what a ZeRO checkpoint's flat fp32 partition is laid out in, so a
checkpoint saved under one order and loaded under another remaps weights silently.
:func:`flat_order_digest` is recorded at save and compared at resume.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FLAT_ORDER_KEY",
    "align_flat_buffer_order",
    "check_flat_order",
    "flat_buffer_element_size",
    "flat_order_digest",
    "refuse_round_robin_gradients",
]

_ALIGN_BYTES = 16

#: Optimizer attributes that hold the flat groups' parameters, in buffer order: ZeRO-1/2,
#: DeepSpeed's BF16_Optimizer, and ZeRO-3 / FP16_Optimizer.
_GROUP_ATTRS = ("bit16_groups", "bf16_groups", "fp16_groups")

#: The client_state key the digest is saved under.
FLAT_ORDER_KEY = "spectramr_flat_param_order"


def flat_buffer_element_size(config: dict[str, Any], optimizer: Any) -> int:
    """Bytes per element of the buffer DeepSpeed will flatten: 2 under bf16/fp16, else the params' own."""
    if any(config.get(k, {}).get("enabled") for k in ("bf16", "fp16")):
        return 2
    for group in optimizer.param_groups:
        for p in group["params"]:
            return p.element_size()
    return 4


def refuse_round_robin_gradients(config: dict[str, Any], world_size: int) -> None:
    """Raise when ZeRO-2 would rebuild the flat buffer in round-robin order.

    ``round_robin_gradients`` interleaves each group by index modulo the world size, which
    puts the parameters :func:`align_flat_buffer_order` moved back among the conv weights.
    """
    if world_size > 1 and config.get("zero_optimization", {}).get("round_robin_gradients"):
        raise ValueError(
            "parallel.deepspeed.round_robin_gradients=true at world size "
            f"{world_size} interleaves ZeRO-2's flat buffer and undoes the 16-byte "
            "parameter alignment that keeps sm_70 cuDNN convs from faulting. "
            "Set parallel.deepspeed.round_robin_gradients: false."
        )


def _aligned_first(params: list[Any], elements: int) -> list[Any]:
    return [p for p in params if not p.numel() % elements] + [
        p for p in params if p.numel() % elements
    ]


def align_flat_buffer_order(optimizer: Any, element_size: int = 4) -> int:
    """Move parameters whose size breaks 16-byte alignment to the end of their group.

    The sort is stable and only reorders within a group, so AdamW's per-element update
    is unchanged and a group without such parameters keeps its order.

    Args:
        optimizer: The client optimizer, before ``deepspeed.initialize``.
        element_size: Bytes per element of the flat buffer
            (:func:`flat_buffer_element_size`).

    Returns:
        int: number of parameters whose position changed.
    """
    elements = max(_ALIGN_BYTES // element_size, 1)
    moved = 0
    for group in optimizer.param_groups:
        params = list(group["params"])
        ordered = _aligned_first(params, elements)
        if any(a is not b for a, b in zip(params, ordered, strict=True)):
            group["params"] = ordered
            moved += sum(a is not b for a, b in zip(params, ordered, strict=True))
    if moved:
        logger.info("[DeepSpeed] moved %d parameters behind the 16-byte-aligned ones", moved)
    return moved


def _live_groups(engine: Any) -> list[list[str]] | None:
    """Parameter names per optimizer group, in the order its state is laid out.

    Returns ``None`` only for an engine without an optimizer or module.

    Raises:
        RuntimeError: the optimizer keeps flat groups under attributes this module does
            not read, so the order cannot be recorded.
    """
    optimizer = getattr(engine, "optimizer", None)
    module = getattr(engine, "module", None)
    if optimizer is None or module is None:
        return None
    names = {id(p): n for n, p in module.named_parameters()}
    for attr in _GROUP_ATTRS:
        groups = getattr(optimizer, attr, None)
        if groups is not None:
            return [[names.get(id(p), "?") for p in group] for group in groups]
    # A torch optimizer (no ZeRO) indexes its state by position in its own groups.
    groups = [list(g["params"]) for g in getattr(optimizer, "param_groups", [])]
    if groups and all(id(p) in names for g in groups for p in g):
        return [[names[id(p)] for p in g] for g in groups]
    raise RuntimeError(
        f"[DeepSpeed] {type(optimizer).__name__} keeps its parameter groups in a form the "
        f"flat-order guard does not read (none of {_GROUP_ATTRS}, and its param_groups are "
        "not the model's parameters); its checkpoint order cannot be recorded or checked."
    )


def _digest(groups: list[list[str]]) -> str:
    return hashlib.sha256("\n\n".join("\n".join(g) for g in groups).encode()).hexdigest()


def flat_order_digest(engine: Any) -> str | None:
    """The digest :func:`check_flat_order` compares, or ``None`` without a ZeRO-1/2 buffer."""
    groups = _live_groups(engine)
    return None if groups is None else _digest(groups)


def _reorder_moved_any(engine: Any, groups: list[list[str]]) -> bool:
    # Model registration order is what the buffer held before the alignment reorder.
    rank = {n: i for i, (n, _) in enumerate(engine.module.named_parameters())}
    return any(g != sorted(g, key=lambda n: rank.get(n, -1)) for g in groups)


def check_flat_order(engine: Any, recorded: str | None, *, where: str) -> None:
    """Raise when a checkpoint's flat-buffer order is not the live one.

    Args:
        engine: The live DeepSpeed engine.
        recorded: The digest the checkpoint carries, ``None`` for one saved before it was
            recorded.
        where: The checkpoint tag directory, named in the error.

    Raises:
        RuntimeError: the orders differ, or the checkpoint carries none and the alignment
            reorder moved a parameter, so its fp32 partition would load into the wrong views.
    """
    groups = _live_groups(engine)
    if groups is None:
        return
    if recorded is None:
        if not _reorder_moved_any(engine, groups):
            return
        raise RuntimeError(
            f"[DeepSpeed] {where} records no flat-buffer parameter order and predates the "
            "16-byte alignment reorder, which moved parameters of this model. Its ZeRO fp32 "
            "partition would load into the wrong parameters. Resume from a checkpoint saved "
            "after the reorder, or restore weights only (module_only)."
        )
    if recorded != _digest(groups):
        raise RuntimeError(
            f"[DeepSpeed] {where} was saved with a different flat-buffer parameter order than "
            "the live model (a checkpoint from before the 16-byte alignment reorder, or a "
            "changed model). Its ZeRO fp32 partition would load into the wrong parameters."
        )

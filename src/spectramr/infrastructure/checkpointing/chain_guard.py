"""Refuse to resume a run whose training transforms ran on another kind of device."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectramr.data.plane.device_chain import DeviceChain

logger = logging.getLogger(__name__)

__all__ = ["ChainDeviceMismatchError", "chain_device", "check_chain_device"]


def _how_to_resume(then: str) -> str:
    """How a run puts its training transforms back on ``then``."""
    if then == "cpu":
        return (
            "resume with the code revision that started it, or set run.device: cpu, which also "
            "trains the model on the CPU"
        )
    return (
        f"set run.device: {then}; when it is already, the start-up log says why this run's chain "
        "stays on the CPU"
    )


class ChainDeviceMismatchError(RuntimeError):
    """The checkpoint's training transforms ran on another kind of device than this run's."""


def chain_device(pipeline: Any) -> str:
    """The device type the run's training transforms run on (``cpu`` without a device chain)."""
    loaders = getattr(pipeline, "data_loaders", None)
    loader = loaders.get("train") if isinstance(loaders, dict) else None
    chain = getattr(loader, "device_chain", None)
    return chain.kind if isinstance(chain, DeviceChain) else "cpu"


def check_chain_device(
    meta: dict[str, Any], pipeline: Any, path: Path, *, validate_only: bool = False
) -> None:
    """Raise when ``meta.chain_device`` differs from this run's; a file without one ran on the CPU.

    The two chains agree within each stage's declared bound, not bitwise, so a resumed run would
    train on inputs that change at the resume step. ``validate_only`` trains nothing: it warns. A
    patch queue's transforms go back to the CPU by themselves: its run may have started there
    because the device could not hold the queue.
    """
    then, now = meta.get("chain_device", "cpu"), chain_device(pipeline)
    if then == now:
        return
    text = f"checkpoint {path} trained with its transforms on {then}, this run has them on {now}"
    if validate_only:
        logger.warning("%s; validate-only loads its weights.", text)
        return
    visits = getattr(getattr(pipeline.data_loaders["train"], "dataset", None), "device_visits", None)
    if then == "cpu" and visits is not None:
        visits.leave_device(f"the transforms of checkpoint {path} ran there")
        return
    raise ChainDeviceMismatchError(
        f"{text}; the two agree within a tolerance, not bitwise, so the training inputs would "
        f"change at the resume step. To continue this run, put its transforms back on {then}: "
        f"{_how_to_resume(then)}. To have them on {now}, start a new run "
        "without --resume. To only score these weights, pass --validate-only."
    )

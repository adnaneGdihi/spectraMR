"""Helpers that more than one CLI command module calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from spectramr.core.compute_device import resolve_torch_device

if TYPE_CHECKING:
    import argparse

    import torch


def _apply_log_level(settings: Any) -> None:
    """Apply a loaded config's log level; lazy so ``--help`` stays torch-free."""
    from spectramr.infrastructure.logging.log_policy import apply_logging_config

    apply_logging_config(settings.logging)


def _resolve_device(spec: str | None, *, pipeline: str = "evaluate") -> torch.device:
    """Resolve the ``--device`` CLI string into a concrete ``torch.device``.

    Thin shell over the SSOT policy in :mod:`spectramr.core.compute_device`.
    ``auto`` picks CUDA when available; for a heavy ``pipeline`` it RAISES when
    no accelerator exists rather than downgrading to CPU, so an sbatch that lost
    its GPU allocation fails loudly instead of burning the wall-clock budget at
    ~100x slowdown (CLAUDE.md pitfalls #9, #10).
    """
    import torch

    decision = resolve_torch_device(spec, pipeline=pipeline, source="cli")
    return torch.device(decision.device)


def parse_slurm_overrides(args: argparse.Namespace) -> dict[str, str]:
    """``--slurm key=value`` pairs plus ``--time``; raises ``ValueError`` on a bad or conflicting one."""
    out: dict[str, str] = {}
    for raw in getattr(args, "slurm", None) or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --slurm {raw!r}: expected 'key=value' form.")
        key, value = raw.split("=", 1)
        out[key.strip()] = value.strip()
    time = getattr(args, "time", None)
    if time is not None:
        if out.get("time", time) != time:
            raise ValueError("Conflicting --time and --slurm time=...; pass one.")
        out["time"] = time
    return out

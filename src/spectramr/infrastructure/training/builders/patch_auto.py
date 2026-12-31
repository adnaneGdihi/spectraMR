"""Resolve ``data.sampling.patch_size: auto`` from a measured training step and the memory budget.

The cost model measures the peak CUDA memory of one training step of the generator (forward,
backward and its optimizer's update, whose state Adam allocates at the first step) at the two
smallest candidates: the part that does not grow with the patch (gradients, optimizer state)
stays fixed, and the rest scales with the voxel count. The budget is the memory owner's
(``core.memory_budget``), scaled down by ``optimization.memory.safety_margin``. Candidates
are multiples of 16 up to the slice; ``max_fitting`` picks the largest that fits.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from spectramr.core.device_backend import backend_for
from spectramr.core.memory_budget import (
    max_fitting,
    memory_budget_bytes,
    resolve_gpu_memory_fraction,
)

__all__ = ["auto_patch_resolver", "candidate_sizes", "patch_budget_bytes"]

#: Candidate in-plane sizes step by this; the probe runs at the smallest.
PATCH_STEP = 16


def _margin(config: Any) -> float:
    margin = float(config.optimization.memory.safety_margin)
    if not 0.0 <= margin < 1.0:
        raise ValueError(
            f"optimization.memory.safety_margin must be in [0, 1) to scale the patch budget, "
            f"got {margin}"
        )
    return margin


def patch_budget_bytes(device: torch.device, margin: float, peak_gb: float | None = None) -> int:
    """The smaller of the device budget and ``peak_gb``, scaled down by ``1 - margin``."""
    available = memory_budget_bytes(device)
    if peak_gb is not None:
        available = min(available, int(peak_gb * 1e9))
    return int(available * (1.0 - margin))


def candidate_sizes(slice_hw: tuple[int, int]) -> list[int]:
    """Multiples of :data:`PATCH_STEP` up to the slice, and the whole slice itself."""
    top = max(slice_hw)
    sizes = list(range(PATCH_STEP, top + 1, PATCH_STEP))
    if not sizes:
        raise ValueError(f"a {slice_hw} slice is smaller than one {PATCH_STEP}-pixel candidate")
    if sizes[-1] != top:
        sizes.append(top)  # a whole slice that fits is taken, so nothing is cropped
    return sizes


def _in_plane(n: int, slice_hw: tuple[int, int]) -> tuple[int, int]:
    return min(n, slice_hw[0]), min(n, slice_hw[1])


def _principal(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, Mapping):
        out = next(iter(out.values()))
    elif isinstance(out, (tuple, list)):
        out = out[0]
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"the generator returned {type(out).__name__}, not a tensor")
    return out


def _optimizer_params(optimizer: torch.optim.Optimizer | None) -> list[torch.Tensor]:
    if optimizer is None:
        return []
    return [p for group in optimizer.param_groups for p in group["params"]]


@contextmanager
def restored_after_step(
    model: nn.Module, optimizer: torch.optim.Optimizer | None
) -> Iterator[None]:
    """Undo a probe step: parameters, optimizer state, gradients, buffers and the RNG."""
    buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    params = _optimizer_params(optimizer)
    saved_params = [p.detach().clone() for p in params]
    saved_state = None if optimizer is None else copy.deepcopy(optimizer.state_dict())
    try:
        with torch.random.fork_rng(devices=_rng_devices(buffers, params)):
            yield
    finally:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, saved in zip(params, saved_params, strict=True):
                p.copy_(saved)
            for name, b in model.named_buffers():
                b.copy_(buffers[name])
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            optimizer.load_state_dict(saved_state)  # drops the state the step allocated


def _rng_devices(*groups: Any) -> list[torch.device]:
    devices = {t.device for g in groups for t in (g.values() if isinstance(g, dict) else g)}
    return [d for d in devices if d.type == "cuda"]


def probe_step(model: nn.Module, x: torch.Tensor, optimizer: torch.optim.Optimizer | None) -> None:
    """One training step on ``x``: forward, backward and, with ``optimizer``, its update."""
    _principal(model(x)).float().abs().mean().backward()
    if optimizer is not None:
        optimizer.step()


def measure_step_bytes(
    model: nn.Module,
    shape: tuple[int, ...],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """Peak CUDA bytes of one training step of ``model`` on ``shape``, optimizer state included.

    The step's update and the optimizer state it allocates are undone afterwards, so the probe
    leaves no trace in training.
    """
    with restored_after_step(model, optimizer):
        backend = backend_for(device)
        backend.synchronize(device)
        backend.reset_peak_memory_stats(device)
        base = backend.memory_allocated(device)
        probe_step(model, torch.randn(shape, device=device), optimizer)
        backend.synchronize(device)
        peak = backend.max_memory_allocated(device) - base
    return int(peak)


def auto_patch_resolver(
    model: nn.Module,
    config: Any,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    measure: Callable[..., int] = measure_step_bytes,
    budget: Callable[..., int] = patch_budget_bytes,
) -> Callable[[tuple[int, int]], tuple[tuple[int, int], dict[str, Any]]]:
    """The resolver ``plan_patch`` calls with the slice size.

    Raises:
        ValueError: The run is not on CUDA (the probe reads CUDA peak memory), or the
            safety margin is outside [0, 1).
    """
    margin = _margin(config)
    if torch.device(device).type != "cuda":
        raise ValueError(
            f"data.sampling.patch_size: auto measures CUDA memory, but the run is on {device}; "
            "declare data.sampling.patch_size"
        )
    batch = int(config.data.loader.batch_size)
    channels = int(config.model.in_channels)

    def probe_at(n: int, slice_hw: tuple[int, int]) -> tuple[tuple[int, int], int]:
        hw = _in_plane(n, slice_hw)
        try:
            return hw, measure(model, (batch, channels, *hw), device, optimizer)
        except Exception as exc:
            raise ValueError(
                f"data.sampling.patch_size: auto could not probe the generator at {hw} "
                f"({type(exc).__name__}: {exc}); declare data.sampling.patch_size"
            ) from exc

    def resolve(slice_hw: tuple[int, int]) -> tuple[tuple[int, int], dict[str, Any]]:
        sizes = candidate_sizes(slice_hw)
        # Two probes split the step into a part fixed in size (gradients, optimizer state)
        # and a part that grows with the voxel count (activations).
        probes = [probe_at(n, slice_hw) for n in sizes[:2]]
        (hw0, b0) = probes[0]
        v0 = hw0[0] * hw0[1]
        if len(probes) == 2 and probes[1][0] != hw0:
            (hw1, b1) = probes[1]
            per_voxel = max(0.0, (b1 - b0) / (hw1[0] * hw1[1] - v0))
        else:
            per_voxel = b0 / v0
        fixed = max(0.0, b0 - per_voxel * v0)

        def cost(n: int) -> int:
            h, w = _in_plane(n, slice_hw)
            return math.ceil(fixed + per_voxel * h * w)

        peak_gb = getattr(config.optimization.memory, "peak_budget_gb", None)
        budget_bytes = budget(device, margin) if peak_gb is None else budget(device, margin, peak_gb)
        n = max_fitting(sizes, cost, budget_bytes)
        chosen = _in_plane(n, slice_hw)
        return chosen, {
            "probes": [[list(hw), b] for hw, b in probes],
            "fixed_bytes": math.ceil(fixed),
            "bytes_per_voxel": per_voxel,
            "budget_bytes": budget_bytes,
            "safety_margin": margin,
            "gpu_memory_cap": resolve_gpu_memory_fraction(),
            "chosen_cost_bytes": cost(n),
            "candidates": [sizes[0], sizes[-1], PATCH_STEP],
            "optimizer_step": optimizer is not None,
        }

    return resolve

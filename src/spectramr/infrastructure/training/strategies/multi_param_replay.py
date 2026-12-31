"""The replay check of predicted tissue maps: signal formula (and, in validation, the simulator)
to coil k-space, against what was measured. No truth is read."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.data.plane.datasets._scanner_twin_replay import replay_anatomy, simulate_replay
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.signal_models.contrast_formulas import contrast_signal
from spectramr.models.losses.elementary import shared_loss

from .multi_param_contrast_sets import contrast_present
from .sense_combined_input import unit_norm_maps

__all__ = ["check_simulator", "fitted_gain", "replay_errors", "replay_loss", "simulator_check"]


def _measured(batch: Any, like: torch.Tensor) -> list[torch.Tensor]:
    keys = ("contrast_kspace", "contrast_mask", "sensitivity_complex")
    found = [read_batch_field(batch, key) for key in keys]
    if absent := [k for k, v in zip(keys, found, strict=True) if v is None]:
        raise ValueError(f"universal.replay needs batch {absent}")
    kspace, mask, coils = (v.to(like.device, non_blocking=True) for v in found)
    return [kspace, mask, unit_norm_maps(coils)]


def fitted_gain(
    predicted: torch.Tensor, measured: torch.Tensor, batch: Any, dims: tuple[int, ...]
) -> torch.Tensor:
    """``predicted`` times the non-negative real gain nearest ``measured`` over ``dims``, in the
    items flagged ``free_contrast_gain`` (each contrast on a scale of its own, so only its shape
    is predicted). Without the flag, ``predicted`` itself."""
    free = read_batch_field(batch, "free_contrast_gain")
    if free is None:
        return predicted
    with torch.no_grad():
        inner = (predicted.conj() * measured).real.sum(dims, keepdim=True).clamp_min(0.0)
        gain = inner / predicted.abs().square().sum(dims, keepdim=True).clamp_min(1e-18)
        free = free.to(gain.device, torch.bool).reshape(-1, *[1] * (gain.dim() - 1))
        gain = torch.where(free, gain, 1.0)
    return predicted * gain


def _centre(mask: torch.Tensor, axis: int) -> torch.Tensor:
    """1 on the contiguous fully sampled lines about the middle of ``axis`` (-2 rows, -1 columns)."""
    full = (mask.amin(-1 if axis == -2 else -2) > 0).int()
    n = full.shape[-1]
    after = full[..., n // 2 :].cumprod(-1)
    before = full[..., : n // 2].flip(-1).cumprod(-1).flip(-1)
    centre = torch.cat([before, after], dim=-1).to(mask.dtype)
    return centre[..., :, None] if axis == -2 else centre[..., None, :]


def _phase(kspace: torch.Tensor, mask: torch.Tensor, coils: torch.Tensor) -> torch.Tensor:
    """``[B, M, H, W]`` unit phasors of the low-resolution image of the fully sampled central lines,
    rows or columns, which undersampling does not alias; 1 where there are none."""
    centre = torch.maximum(*torch.broadcast_tensors(_centre(mask, -2), _centre(mask, -1)))
    phase = torch.sgn((coils.conj() * ifft2c(kspace * centre[..., None, :, :])).sum(-3))
    return torch.where(phase == 0, torch.ones_like(phase), phase)


def replay_loss(
    pred: dict, batch: Any, request: tuple, held: torch.Tensor | None = None
) -> torch.Tensor:
    """``[B]``: the mean of :func:`replay_errors` over the requested contrasts, or over those
    ``held`` ``[B, M]`` says were measured (default: ``contrast_present`` of the batch)."""
    error = replay_errors(pred, batch, request)
    held = contrast_present(batch, error.device) if held is None else held
    if held is None:
        return error.mean(1)
    held = held[:, request[2]].to(error.device, error.dtype)
    return torch.where(held > 0, error, 0.0).sum(1) / held.sum(1).clamp_min(1.0)


def replay_errors(pred: dict, batch: Any, request: tuple) -> torch.Tensor:
    """``[B, M]``: the relative k-space error of the signal
    formulas of the predicted maps. Each contrast takes the low-resolution phase of its own
    measured centre, so the magnitude is what is tested."""
    kinds, params, picked = request
    kspace, mask, coils = _measured(batch, pred["t1_ms"])
    kspace, mask = kspace[:, picked], mask[:, picked]
    signal = contrast_signal(pred, kinds, params)
    image = signal * _phase(kspace, mask, coils[:, None])
    predicted = mask[:, :, None] * fft2c(coils[:, None] * image[:, :, None])
    measured = mask[:, :, None] * kspace
    gained = fitted_gain(predicted, measured, batch, (-3, -2, -1))
    return shared_loss("relative_kspace_residual")(gained, measured)


@torch.no_grad()
def simulator_check(config: Any, pred: dict, batch: Any, picked: list[int]) -> torch.Tensor:
    """The same error with the k-space of the full simulator; item by item, protocol by protocol."""
    kspace, mask, coils = _measured(batch, pred["t1_ms"])
    acquisition = read_batch_field(batch, "acquisition_vector")
    if acquisition is None:
        raise ValueError("replay.verify: simulator needs batch['acquisition_vector']")
    errors = []
    for b in range(kspace.shape[0]):
        maps = {k: pred[k][b].float() for k in ("t1_ms", "t2_ms", "pd", "adc") if k in pred}
        simulated = simulate_replay(config, maps, coils[b], mask[b], acquisition[b], picked)
        # The simulator has no phase of the real scan: its magnitude gets the measured one.
        phase = _phase(kspace[b, picked], mask[b, picked], coils[b])
        again = (coils[b].conj() * ifft2c(simulated)).sum(1)
        image = again.abs() * phase
        replayed = mask[b, picked][:, None] * fft2c(coils[b] * image[:, None])
        residual = shared_loss("relative_kspace_residual")
        errors.append(residual(replayed[None], kspace[b, picked][None]).mean())
    return torch.stack(errors).mean()


def check_simulator(config: Any, contrasts: list[int] | None) -> None:
    """Refused when the run starts, not at its first validation."""
    if config is not None and config.phase_encode_axis == -1:
        raise ValueError(
            "replay.verify: simulator replays row lines; scanner_twin.phase_encode_axis -1 serves "
            "columns: use verify: signal"
        )
    if config is not None and contrasts is None:
        contrasts = list(range(len(next(iter(config.protocol_of.values()), ()))))
    replay_anatomy(config, contrasts or [])

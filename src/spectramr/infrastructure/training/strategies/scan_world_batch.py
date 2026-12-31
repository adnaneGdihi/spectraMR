"""The blocks of :mod:`spectramr.core.scan_blocks` from a session batch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from spectramr.core.scan_faults import FAULT_NAMES, MOTION_STEPS
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.signal_models.contrast_formulas import follows_formula

from .multi_param_terms import item_weights

__all__ = ["session_blocks"]

Block = tuple[torch.Tensor, torch.Tensor]


def _absent(batch: Any, name: str, device: torch.device) -> torch.Tensor | None:
    """Zeros in the place of ``name`` where the batch flags who has one; NaN for an item that should."""
    has = read_batch_field(batch, f"has_{name}")
    if has is None:
        return None
    scans = _field(batch, "observed_contrasts", device)
    if name == "motion_path":
        zeros = scans.new_zeros(*scans.shape[:2], 6 * MOTION_STEPS)
    else:
        zeros = torch.zeros_like(scans[:, :1])
    # Not read here: a look at the flag would wait for the GPU in every step.
    held = torch.as_tensor(has, device=device).bool().view(-1, *[1] * (zeros.dim() - 1))
    return zeros.masked_fill(held, float("nan"))


def _field(batch: Any, name: str, device: torch.device) -> torch.Tensor:
    value = read_batch_field(batch, name)
    if value is None:
        value = _absent(batch, name, device)
    if value is None:
        raise ValueError(
            f"the scan world model reads {name!r}, which the batch lacks; serve it (item: session, "
            "scan_record: true) or drop its block from training.scan_world.blocks"
        )
    return value.to(device, non_blocking=True)


def _present(batch: Any, like: torch.Tensor, key: str) -> torch.Tensor:
    """``[B, scans, 1, ...]``: the scans the patient got whose ``key`` is known."""
    present = read_batch_field(batch, "contrast_present")
    held = like.new_ones(like.shape[:2]) if present is None else present.to(like)
    return item_weights(batch, held, key).view(*like.shape[:2], *[1] * (like.dim() - 2))


def _maps(*names: str, inside: str | None = None) -> Callable[[Any, torch.device], Block]:
    """The maps ``names`` of the patient as one block, known where the mask ``inside`` is 1."""

    def of(batch: Any, device: torch.device) -> Block:
        value = torch.cat([_field(batch, name, device) for name in names], dim=1)[:, None]
        mask = None if inside is None else read_batch_field(batch, inside)
        known = torch.ones_like(value[:, :, :1]) if mask is None else mask.to(value)[:, None]
        return value, torch.cat([item_weights(batch, known, name) for name in names], dim=2)

    return of


def _coils(batch: Any, device: torch.device) -> Block:
    maps = _field(batch, "sensitivity_complex", device)
    value = torch.cat([maps.real, maps.imag], dim=1)[:, None]
    return value, item_weights(batch, torch.ones_like(value), "sensitivity_complex")


def _settings(batch: Any, device: torch.device) -> Block:
    value = _field(batch, "acquisition_vector", device)
    known = _present(batch, value, "acquisition_vector")
    table = read_batch_field(batch, "acquisition_params")
    rows = [0.0] * value.shape[1] if table is None else [float(follows_formula(r)) for r in table]
    formula = value.new_tensor(rows)[None, :, None].expand(len(value), -1, 1)
    told = known if table is not None else torch.zeros_like(known)
    return torch.cat([value, formula], dim=2), torch.cat([known.expand_as(value), told], dim=2)


def _faults(batch: Any, device: torch.device) -> Block:
    value = _field(batch, "fault_strength", device)
    known = _field(batch, "fault_known", device)
    return value, known * _present(batch, value, "fault_strength")


def _motion(batch: Any, device: torch.device) -> Block:
    path = _field(batch, "motion_path", device).flatten(2)
    known = _field(batch, "fault_known", device)[..., FAULT_NAMES.index("motion"), None]
    known = item_weights(batch, known * _present(batch, path, "fault_strength"), "motion_path")
    return path, known.expand_as(path)


def _images(key: str) -> Callable[[Any, torch.device], Block]:
    def of(batch: Any, device: torch.device) -> Block:
        value = _field(batch, key, device)[:, :, None]
        return value, _present(batch, value, key).expand_as(value)

    return of


_READERS: dict[str, Callable[[Any, torch.device], Block]] = {
    "object": _maps("t1_ms", "t2_ms", "pd", "adc", inside="map_mask"),
    "field": _maps("error_b0_hz", "error_b1"),
    "coils": _coils,
    "settings": _settings,
    "motion": _motion,
    "faults": _faults,
    "scan": _images("observed_contrasts"),
    "clean": _images("reference_contrasts"),
}


def session_blocks(batch: Any, names: Sequence[str], device: torch.device) -> dict[str, Block]:
    """``name -> (value, known)`` ``[B, scans, ...]`` in physical units; one scan for a block of the
    whole session. ``known`` is 0 for a scan the patient did not get and a truth the batch lacks."""
    return {name: _READERS[name](batch, device) for name in names}

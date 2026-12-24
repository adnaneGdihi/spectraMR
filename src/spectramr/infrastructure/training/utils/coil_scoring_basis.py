"""The coil basis validation scores in: raw coils, whatever basis the arm trains in.

``data.coils.whitening`` serves k-space mixed by ``Sigma^{-1/2}``, and training loss and
DC stay there (the guard's noise level is isotropic in that basis). Every validation
metric, the held-out judge, the input-noise gain and the debug snapshot's ``input_raw``
and ``target`` are read in the raw basis instead, which is what predict returns (#2067):
a judge slope ``Re<z, y_a> / P(z)`` or a ring power is not invariant under a non-unitary
``W``. The loader publishes ``Sigma^{1/2}`` per sample as ``coil_unwhitener``; this
module applies it, and is the one owner of that mapping on the scoring side.

Whitening is linear and refused together with log compression, so mapping back commutes
with the loader's percentile divide and needs no denormalisation first.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.stage_common.stage_keys import UNWHITENER_KEY
from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    batch_tensor,
    fold_depth,
    unfold_depth,
)

__all__ = [
    "UNWHITENER_KEY",
    "batch_unwhitener",
    "kspace_to_raw_basis",
    "maps_to_raw_basis",
    "raw_basis_batch",
    "stashed_unwhitener",
    "to_raw_basis",
    "to_raw_basis_all",
]


def _whitening_enabled(config: Any) -> bool:
    # Settings always carry data.coils.whitening; stand-ins that omit the block, or whose
    # auto-attribute is not ``True``, declare no whitening.
    coils = getattr(getattr(config, "data", None), "coils", None)
    return getattr(getattr(coils, "whitening", None), "enabled", False) is True


def batch_unwhitener(batch_data: Any, config: Any) -> torch.Tensor | None:
    """The batch's ``[B, C, C]`` ``Sigma^{1/2}``, or None on an arm that does not whiten.

    Raises:
        ValueError: on a whitening arm whose batch carries none, or the reverse.
    """
    unwhitener = batch_tensor(batch_data, UNWHITENER_KEY)
    enabled = _whitening_enabled(config)
    if enabled and unwhitener is None:
        raise ValueError(
            "data.coils.whitening.enabled, but the validation batch carries no "
            f"{UNWHITENER_KEY!r}; metrics would be scored in the whitened basis."
        )
    if unwhitener is not None and not enabled:
        raise ValueError(
            f"the batch carries {UNWHITENER_KEY!r} but data.coils.whitening is off; the "
            "chain whitened data the config does not declare."
        )
    return unwhitener


def stashed_unwhitener(unwhitener: torch.Tensor | None, config: Any) -> torch.Tensor | None:
    """A training step's stashed ``batch_unwhitener``, checked against the arm.

    Raises:
        ValueError: on a whitening arm that reaches its train_* metrics with none, which
            would score them in the whitened basis while val_* score raw coils.
    """
    if unwhitener is None and _whitening_enabled(config):
        raise ValueError(
            "data.coils.whitening.enabled, but the training step stashed no "
            f"{UNWHITENER_KEY!r}; train_* would be scored in the whitened basis."
        )
    return unwhitener


def to_raw_basis(x: torch.Tensor | None, unwhitener: torch.Tensor | None) -> torch.Tensor | None:
    """``x`` (``[N, C, H, W]`` complex or ``[N, 2C, H, W]`` interleaved) in raw coils.

    ``N`` is the batch, or a whole multiple of it when depth was folded into the batch
    sample-major; ``None`` for either argument returns ``x`` unchanged.
    """
    if x is None or unwhitener is None:
        return x
    rows = unwhitener.shape[0]
    if x.shape[0] != rows:
        if x.shape[0] % rows != 0:
            raise ValueError(
                f"coil_unwhitener has {rows} rows and the tensor {x.shape[0]}; cannot pair them."
            )
        unwhitener = unwhitener.repeat_interleave(x.shape[0] // rows, dim=0)
    return whiten_coils(x, unwhitener.to(x.device))


def maps_to_raw_basis(
    maps: torch.Tensor | None, unwhitener: torch.Tensor | None
) -> torch.Tensor | None:
    """Complex ``[N, C, H, W]`` coil maps in raw coils, unit coil-RSS per pixel.

    A map estimated (or served) unit-RSS in the whitened basis is ``W S / |W S|``;
    ``Sigma^{1/2}`` of it is ``S / |W S|``, which weights each pixel by up to
    ``sqrt(cond Sigma)``. Renormalising gives ``S / |S|``, the raw-basis unit map.
    """
    raw = to_raw_basis(maps, unwhitener)
    if raw is None or unwhitener is None:
        return raw
    if not torch.is_complex(raw):
        raise ValueError(f"coil maps must be complex to renormalise, got {raw.dtype}.")
    return unit_coil_rss(raw, coil_dim=1)


def to_raw_basis_all(
    tensors: Mapping[str, torch.Tensor | None], unwhitener: torch.Tensor | None
) -> dict[str, torch.Tensor | None]:
    """:func:`to_raw_basis` over every value of ``tensors``."""
    return {k: to_raw_basis(v, unwhitener) for k, v in tensors.items()}


#: Batch keys holding coil k-space; ``input_prepared`` is not one of them, since it is
#: what the model sees and stays whitened.
_RAW_BASIS_KSPACE_KEYS = frozenset(
    {
        "input",
        "target",
        "kspace",
        "measured_kspace",
        "input_alt",
        "heldout_a",
        "heldout_b",
        "input_measured",
    }
)
#: Batch keys holding coil maps (``TrainingBatch`` files ``sensitivity`` under ``coil_maps``).
_RAW_BASIS_MAP_KEYS = ("sensitivity_complex", "coil_maps")


def kspace_to_raw_basis(
    x: torch.Tensor | None, unwhitener: torch.Tensor | None
) -> torch.Tensor | None:
    """Coil k-space ``[B, 2C, H, W]`` or TorchIO's ``[B, 2C, H, W, D]`` in raw coils."""
    if x is None or unwhitener is None:
        return x
    return _folded(x, unwhitener, maps=False)


def _folded(x: torch.Tensor, unwhitener: torch.Tensor, *, maps: bool) -> torch.Tensor:
    """``x`` in raw coils, TorchIO depth folded into the batch for the mix and unfolded after."""
    flat, layout = fold_depth(x)
    raw = to_raw_basis(flat, unwhitener)
    if maps:
        raw = unit_coil_rss(raw, coil_dim=1)
    return unfold_depth(raw, layout)


def raw_basis_batch(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """A batch's tensors with its coil keys mapped to raw coils, for ``input_raw``.

    Coil k-space and complex maps (``[B, C, H, W]`` or TorchIO's ``[B, C, H, W, D]``)
    are mapped back; maps are renormalised to unit coil-RSS and ``sensitivity`` becomes
    their modulus. A magnitude-only map cannot be mapped back, and the snapshot must not
    stop training, so it is left whitened and named in the returned notes. A batch
    without ``coil_unwhitener`` comes back unchanged, with no notes.
    """
    unwhitener = tensors.get(UNWHITENER_KEY)
    if unwhitener is None:
        return dict(tensors), {}
    out = dict(tensors)
    notes: dict[str, str] = {}
    for key in _RAW_BASIS_KSPACE_KEYS & set(out):
        out[key] = _folded(out[key], unwhitener, maps=False)
    for key in _RAW_BASIS_MAP_KEYS:
        if key not in out:
            continue
        if torch.is_complex(out[key]):
            out[key] = _folded(out[key], unwhitener, maps=True)
            notes[key] = "raw"
        else:
            notes[key] = "whitened: magnitude-only, cannot be mapped back"
    if "sensitivity" in out:
        if "sensitivity_complex" in out and torch.is_complex(out["sensitivity_complex"]):
            out["sensitivity"] = out["sensitivity_complex"].abs()
            notes["sensitivity"] = "raw (modulus of sensitivity_complex)"
        else:
            notes["sensitivity"] = "whitened: magnitude-only, cannot be mapped back"
    return out, notes

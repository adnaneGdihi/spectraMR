"""The full-coil reference an ``eval_keep`` pass scores its image metrics against.

``data.coils.eval_keep_reference: full`` drops coils from the input only: ``coil_subset``
keeps the unmasked target as ``target_full_coil`` beside the masked ``target``. Which one a
metric reads depends on whether it is defined per coil:

* **Image metrics** (the main pass, the zero-filled baseline and the measured-map family)
  compare combined images. Maps are estimated once from the full-coil reference; the target
  is combined with all of them and the prediction with the kept ones (the measured-map family:
  with its measured maps), each divided by its own coverage ``sum |S|^2``
  (``coil_combine_sense``). Both sides are scored only on the **kept support**, the pixels
  where the kept coils' coverage reaches :data:`COVERAGE_FLOOR` of the full coverage, with
  every metric normalised over that support (``support_metrics``), and
  ``val_kept_coverage_fraction`` reports how much of the object that support holds. On it a perfect subset reconstruction reads as the full-coil image, so the
  rows measure reconstruction, not lost coverage. Maps renormalised over the kept coils alone
  would return ``rho * |S_kept|``, which is what the measured-map family carries by
  construction: measurement-only maps cannot know the dropped coils' share.
* **Per-coil quantities** (loss, ring judge, gain, spread, bin errors and the
  measurement-aware functionals) are defined on the kept coils only, so they keep the masked
  target: a dropped coil's zero prediction is never compared with a non-zero one.

Under ``full`` every ``eval_keep`` row takes this path, the all-coils row included, so rows
differ only by the kept coils.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.config.schemas.coil_basis_rules import eval_keep_full
from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.data.stage_common.stage_keys import (
    COIL_KEEP_KEY,
    EVAL_KEEP_REFERENCES,
    FULL_COIL_REFERENCE_KEY,
)
from spectramr.infrastructure.physics.fft_ops import sense_adjoint
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    batch_tensor,
    flatten_like,
)
from spectramr.infrastructure.training.utils.support_metrics import SUPPORT_RECORD, SupportViews

__all__ = [
    "COVERAGE_FLOOR",
    "FullCoilReference",
    "full_coil_reference",
    "kept_coverage_fraction",
    "kept_support",
    "reference_families",
    "reference_image",
    "reference_views",
]

#: ``coil_combine_sense``'s relative support floor, applied to both sides of the pair.
COVERAGE_FLOOR: float = 1e-2

_KEPT = "kept coils of the target"
_SUPPORT = (
    f", both divided by their coverage and scored only where the kept coils' coverage is at "
    f"least {COVERAGE_FLOOR} of the full coverage (val_kept_coverage_fraction); " + SUPPORT_RECORD
)
_FULL = (
    "full-coil target combined with maps estimated from its ACS; the prediction's kept "
    "coils combined with the same maps" + _SUPPORT
)
_FULL_MEASURED = (
    "full-coil target combined with maps estimated from its ACS; the prediction combined "
    "with its measured (kept-coil) maps" + _SUPPORT + "; carries the kept-coverage shading"
)
_PER_COIL_FAMILIES = (
    "loss",
    "per_coil_kspace_metrics",
    "measurement_aware_functionals",
)


def reference_families(reference: str) -> dict[str, str]:
    """What each metric family scores against under ``eval_keep_reference``, for provenance.

    Raises:
        ValueError: on a reference outside :data:`EVAL_KEEP_REFERENCES`.
    """
    if reference not in EVAL_KEEP_REFERENCES:
        raise ValueError(
            f"eval_keep_reference must be one of {EVAL_KEEP_REFERENCES}, got {reference!r}."
        )
    image = _FULL if reference == "full" else _KEPT
    return {
        "image_metrics": image,
        "zero_filled_baseline": image,
        "measured_map_family": _FULL_MEASURED if reference == "full" else _KEPT,
        **dict.fromkeys(_PER_COIL_FAMILIES, _KEPT),
    }


@dataclass(frozen=True)
class FullCoilReference:
    """A pass's full-coil target and kept-coil set, flattened to the scored batch.

    Attributes:
        kspace: The full-coil target in the scored target's layout, units and basis.
        keep: ``[N, C]`` bool, the coils the input kept.
    """

    kspace: torch.Tensor
    keep: torch.Tensor


def full_coil_reference(
    batch_data: Any, like: torch.Tensor, config: Any
) -> FullCoilReference | None:
    """The batch's full-coil reference under ``eval_keep_reference: full``, else ``None``.

    ``like`` is the scored target (``[N, 2C, H, W]`` interleaved or complex ``[N, C, H, W]``,
    depth folded into the batch). The config is read only when the batch carries either key.

    Raises:
        ValueError: when the batch and ``data.coils.eval_keep_reference`` disagree, or a
            shape does not pair with ``like``.
    """
    reference = batch_tensor(batch_data, FULL_COIL_REFERENCE_KEY)
    keep = batch_tensor(batch_data, COIL_KEEP_KEY)
    if reference is None and keep is None:
        return None
    full = eval_keep_full(config.data.coils)
    if reference is None:
        if full:
            raise ValueError(
                f"eval_keep_reference: full, but the batch carries no {FULL_COIL_REFERENCE_KEY!r}; "
                "the image metrics would score against the masked target."
            )
        return None
    if not full:
        raise ValueError(
            f"the batch carries {FULL_COIL_REFERENCE_KEY!r} but eval_keep_reference="
            f"{config.data.coils.eval_keep_reference!r}, eval_keep={config.data.coils.eval_keep!r}."
        )
    if keep is None:
        raise ValueError(f"{FULL_COIL_REFERENCE_KEY!r} arrived without {COIL_KEEP_KEY!r}.")
    kspace = flatten_like(reference, like, name=FULL_COIL_REFERENCE_KEY)
    if torch.is_complex(kspace) != torch.is_complex(like):
        kspace = (
            as_interleaved(kspace)
            if torch.is_complex(kspace)
            else as_complex_coils(kspace, name=FULL_COIL_REFERENCE_KEY)
        )
    if kspace.shape != like.shape:
        raise ValueError(
            f"{FULL_COIL_REFERENCE_KEY!r} {tuple(kspace.shape)} is not served in the target's "
            f"layout {tuple(like.shape)}."
        )
    coils = kspace.shape[1] if torch.is_complex(kspace) else kspace.shape[1] // 2
    keep = keep.to(device=kspace.device, dtype=torch.bool).reshape(keep.shape[0], -1)
    if kspace.shape[0] % keep.shape[0] != 0 or keep.shape[1] != coils:
        raise ValueError(
            f"{COIL_KEEP_KEY!r} {tuple(keep.shape)} does not pair with the reference "
            f"{tuple(kspace.shape)}."
        )
    keep = keep.repeat_interleave(kspace.shape[0] // keep.shape[0], dim=0)
    return FullCoilReference(kspace=kspace, keep=keep)


def _coverage(maps: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(kept, full)`` coverage ``sum |S|^2``, ``[N, 1, H, W]`` each."""
    power = maps.abs().square()
    kept = (power * keep[:, :, None, None].to(power.dtype)).sum(dim=1, keepdim=True)
    return kept, power.sum(dim=1, keepdim=True)


def kept_support(maps: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``[N, 1, H, W]`` bool: where the kept coils' coverage reaches the floor of the full peak."""
    kept, full = _coverage(maps, keep)
    peak = full.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
    return kept >= COVERAGE_FLOOR * peak


def kept_coverage_fraction(maps: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of the object support (full coverage at the floor) the kept support holds.

    A device scalar, so it rides the strategy's one fused host transfer.
    """
    _, full = _coverage(maps, keep)
    peak = full.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
    obj = (full >= COVERAGE_FLOOR * peak).flatten(1).sum(dim=1)
    inside = kept_support(maps, keep).flatten(1).sum(dim=1)
    return (inside.float() / obj.clamp_min(1).float()).mean()


def _combined_reference(reference: FullCoilReference, maps: torch.Tensor) -> torch.Tensor:
    """The full-coil target combined with all of ``maps``, complex ``[N, 1, H, W]``."""
    ref_c = as_complex_coils(reference.kspace, name=FULL_COIL_REFERENCE_KEY)
    return sense_adjoint(
        ref_c, smaps=maps.to(ref_c.device), normalize=True, min_support_frac=COVERAGE_FLOOR
    )


def reference_image(reference: FullCoilReference, maps: torch.Tensor | None) -> torch.Tensor:
    """``|full-coil target|`` before the kept-support zeroing, the same for every kept set.

    The image metrics take their ``data_range`` from it, so every ``eval_keep`` row of a slice
    is scored on one range and rows differ only by the kept coils.

    Raises:
        ValueError: without maps, as :func:`reference_views` does.
    """
    if maps is None:
        raise ValueError(
            "eval_keep_reference: full combines the reference with maps estimated from it; "
            "physics.coil_processing.estimation returned none."
        )
    return _combined_reference(reference, maps).abs()


def reference_views(
    pred: torch.Tensor,
    reference: FullCoilReference,
    maps: torch.Tensor | None,
    *,
    pred_maps: torch.Tensor | None = None,
) -> SupportViews:
    """Image-metric views of ``pred`` against the full-coil reference, on the kept support.

    ``maps`` are complex ``[N, C, H, W]``, estimated from the full-coil reference; they combine
    the target and define the kept support. ``pred_maps`` (the measured-map family's) combine
    the prediction in their place. ``pred`` is coil k-space in the reference's units and basis,
    interleaved or complex.

    Raises:
        ValueError: without maps, since there is then no combine to share.
    """
    if maps is None:
        raise ValueError(
            "eval_keep_reference: full combines both sides with maps estimated from the "
            "full-coil reference; physics.coil_processing.estimation returned none."
        )
    maps = maps.to(reference.kspace.device)
    keep = reference.keep[:, :, None, None]
    kept_maps = (maps if pred_maps is None else pred_maps.to(maps.device)) * keep.to(
        maps.real.dtype
    )
    support = kept_support(maps, reference.keep)
    pred_c = as_complex_coils(pred, name="pred")
    complex_pred = sense_adjoint(
        pred_c, smaps=kept_maps, normalize=True, min_support_frac=COVERAGE_FLOOR
    )
    complex_target = _combined_reference(reference, maps)
    complex_pred = complex_pred * support
    complex_target = complex_target * support
    return SupportViews(
        complex_pred.abs(), complex_target.abs(), complex_pred, complex_target, support
    )

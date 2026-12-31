"""What a validation batch carries beyond ``(input, target)``, for the metrics that need it.

The validation loop hands ``ModelValidationMixin.validation_step`` two tensors,
flattened ``[B, C, H, W, D] -> [B*D, C, H, W]`` and ComplexGuard-interleaved by
``pipelines/train.py``. Everything else rides the batch untouched, so a metric
that declares ``needs=("coil_maps",)`` had no route to its maps: the recon path
called the computer without a ``MetricContext`` and got ``nan``. This module reads
the extra fields off the batch and brings each to the shape the two tensors have.

**Which metrics get a context.** Only those whose every declared ``need`` is a
field this path supplies (:data:`SUPPLIED_FIELDS`); ``reconstructor`` is the
validation forward on the model's own input. A metric needing more -- a
``prior_model`` -- keeps its old context-free call rather than receiving a context
that is silently missing half of what it declared.

The flatten is repeated here, not imported: its owner sits in ``pipelines/``,
which this layer may not import (non-negotiable 5). Where the two could
disagree -- square padding of a non-square slice -- the shapes are compared and a
mismatch raises instead of being padded a second way.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from spectramr.core.metrics.bold_activation import BOLD_FIELDS
from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.saturation_regions import SERIES_FIELDS
from spectramr.core.metrics.sense_image_metrics import (
    SENSE_METRIC_NAMES,  # noqa: F401  registers the SENSE/unobservable metrics
)
from spectramr.data.batch_fields import batch_tensor

__all__ = [
    "SUPPLIED_FIELDS",
    "alternate_input",
    "batch_tensor",
    "context_metric_names",
    "earlier_visit",
    "flatten_like",
    "heldout_presence",
    "heldout_repetitions",
    "repetition_like",
    "sampling_mask",
    "unread_repetition",
]

#: ``MetricContext`` fields the validation path can fill from a batch.
SUPPLIED_FIELDS: frozenset[str] = frozenset(
    {
        "coil_maps",
        "y_kspace",
        "pred_alt",
        "alt_kspace",
        "heldout_a",
        "mask",
        "reconstructor",
        "model_input",
        "noise_cov",
        "change_sums",
        *BOLD_FIELDS,
        *SERIES_FIELDS,
    }
)


def context_metric_names(computer: Any) -> tuple[str, ...]:
    """Configured metrics that need a context this path can fully supply.

    A computer that cannot list its metrics (a test double) has none to route.
    """
    lister = getattr(computer, "get_metric_names", None)
    if not callable(lister):
        return ()
    names: Iterable[str] = lister()
    return tuple(
        name
        for name in names
        if MetricsRegistry.needs_context(name)
        and set(MetricsRegistry.needs(name)) <= SUPPLIED_FIELDS
    )


def fold_depth(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int] | None]:
    """``(B, C, H, W, D)`` -> ``(B*D, C, H, W)`` plus what unfolds it; 4-D passes through.

    The loop hands TorchIO's layout through unchanged, and every consumer of a
    validation batch here is a per-slice coil operation, so depth folds into
    the batch once and unfolds only where a forward expects the original layout.
    """
    if x.ndim != 5:
        return x, None
    b, c, h, w, d = x.shape
    return x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w), (b, d)


def unfold_depth(x: torch.Tensor, layout: tuple[int, int] | None) -> torch.Tensor:
    """Inverse of :func:`fold_depth`; a ``None`` layout is the 4-D identity."""
    if layout is None:
        return x
    b, d = layout
    return x.reshape(b, d, *x.shape[1:]).permute(0, 2, 3, 4, 1)


def flatten_like(tensor: torch.Tensor, like: torch.Tensor, *, name: str) -> torch.Tensor:
    """The loop's depth-into-batch flatten, then a hard shape check against ``like``.

    A 5-D ``like`` is the input of a volumetric model, whose depth the loop does not fold.
    """
    if tensor.ndim == 5 and like.ndim == 4:
        tensor = fold_depth(tensor)[0]
    aligned = tensor.ndim == like.ndim and tensor.ndim in (4, 5)
    if not aligned or tensor.shape[0] != like.shape[0] or tensor.shape[2:] != like.shape[2:]:
        raise ValueError(
            f"validation batch field {name!r} has shape {tuple(tensor.shape)} but the "
            f"tensor it must align with is {tuple(like.shape)}. The loop square-pads "
            "input/target to data.sampling.patch_size and this field was not padded; "
            "serve slices at the patch size instead."
        )
    return tensor.to(like.device, non_blocking=True)


def sampling_mask(batch_data: Any, like: torch.Tensor) -> torch.Tensor | None:
    """The loader's ``mask`` (the Cartesian masking transform writes it) flattened to ``like``."""
    mask = batch_tensor(batch_data, "mask")
    return None if mask is None else flatten_like(mask, like, name="mask")


def alternate_input(
    batch_data: Any, like: torch.Tensor, key: str = "input_alt"
) -> torch.Tensor | None:
    """``key`` (a second repetition) in the exact layout the model received ``input`` in."""
    alt = batch_tensor(batch_data, key)
    if alt is None:
        return None
    if torch.is_complex(alt):
        alt = as_interleaved(alt)
    alt = flatten_like(alt, like, name=key)
    if alt.shape != like.shape:
        raise ValueError(
            f"{key} {tuple(alt.shape)} does not match input {tuple(like.shape)}; "
            "the second repetition must be served in the input's layout."
        )
    return alt


def unread_repetition(batch_data: Any, like: torch.Tensor, key: str = "heldout_a") -> torch.Tensor:
    """A held-out repetition in the input's layout: ``heldout_a``, neither the input nor
    ``input_alt``, or ``heldout_b``.
    """
    third = alternate_input(batch_data, like, key=key)
    if third is None:
        raise ValueError(f"validation needs `{key}`: set data.emit_heldout_repetitions: true.")
    present = batch_tensor(batch_data, "heldout_b_present")
    # A 2-repetition group's heldout_a is input_alt itself. One host read per validation batch.
    if present is not None and not bool(present.all()):
        raise ValueError(
            "a 2-repetition group has no repetition besides the input and `input_alt`; "
            "exclude it via data.pairing.contrasts."
        )
    return third


def earlier_visit(batch_data: Any, like: torch.Tensor, scans: int) -> torch.Tensor:
    """The fully sampled earlier visit: ``heldout_b``, or its mean with ``heldout_a`` for two scans.

    The loader has phase-aligned both to the input.
    """
    visit = unread_repetition(batch_data, like, key="heldout_b")
    return visit if scans == 1 else (visit + unread_repetition(batch_data, like)) / 2


def heldout_repetitions(batch_data: Any, like: torch.Tensor) -> dict[str, torch.Tensor]:
    """The batch's ``heldout_a``/``heldout_b`` in ``like``'s layout; absent keys are left out.

    ``like`` is the validation target: the judge scores the prediction against these, so they
    must arrive in its channel layout, depth folded into the batch.
    """
    out: dict[str, torch.Tensor] = {}
    for key in ("heldout_a", "heldout_b"):
        rep = repetition_like(batch_data, key, like)
        if rep is not None:
            out[key] = rep
    return out


def repetition_like(batch_data: Any, key: str, like: torch.Tensor) -> torch.Tensor | None:
    """The batch's repetition ``key`` in the target ``like``'s layout, or None when absent."""
    rep = batch_tensor(batch_data, key)
    if rep is None:
        return None
    rep = flatten_like(rep, like, name=key)
    if torch.is_complex(rep) != torch.is_complex(like):
        rep = as_interleaved(rep) if torch.is_complex(rep) else as_complex_coils(rep, name=key)
    if rep.shape != like.shape:
        raise ValueError(
            f"{key} {tuple(rep.shape)} does not match the target {tuple(like.shape)}; "
            "a repetition scored against the prediction must be served in the target's layout."
        )
    return rep


def heldout_presence(
    batch_data: Any, like: torch.Tensor, key: str = "heldout_b_present"
) -> torch.Tensor | None:
    """``key`` per slice of ``like`` (each subject's flag over its depth), or None.

    The loader zero-fills ``heldout_b`` (``target_alt``) for a group with two repetitions and
    says so in ``heldout_b_present`` (``target_alt_present``).
    """
    flag = batch_tensor(batch_data, key)
    if flag is None:
        return None
    flag = flag.reshape(-1).to(device=like.device, dtype=torch.float32)
    slices = like.shape[0]
    if slices % flag.numel() != 0:
        raise ValueError(
            f"{key} has {flag.numel()} entries for {slices} slices; expected one "
            "per subject or one per slice."
        )
    return flag.repeat_interleave(slices // flag.numel())

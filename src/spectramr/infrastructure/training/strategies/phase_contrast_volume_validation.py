"""Assemble phase-contrast validation slices into subject volumes and score them.

Flow items are readout slices, and divergence or mass conservation exist only on
a volume. The validation loader is unshuffled, so a subject's slices arrive
consecutively; each subject is scored the moment its ``n_slices``-th slice
arrives and its slices are freed, so at most one or two subjects are held at a
time. A subject still open when validation ends was cut short (a validation cap)
or split across ranks, and :meth:`FlowVolumeAccumulator.finalize` raises rather
than score a partial volume.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.flow_masks import interior
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.flow_metrics import (
    ConsistencyOfMass,
    NetFlowError,
    NormalisedDivergence,
    VelocityRMSEROI,
)
from spectramr.core.metrics.outcome import MetricNotApplicableError
from spectramr.infrastructure.physics.leray_projection import soft_leray_projection
from spectramr.infrastructure.physics.signal_models.flow_encoding import (
    phase_difference,
    wrap_phase,
)

#: Appended to each volume metric's key when the velocity is scored after the soft Leray projection.
PROJECTED_SUFFIX = "_div_projected"

#: The metrics that compare with the true velocity.
_AGAINST_TRUTH = ("velocity_rmse_roi_volume", "net_flow_error")

_SLICE_FIELDS = ("velocity", "velocity_true", "vessel_mask", "inlet_mask", "outlet_mask")


def velocity_error(
    images: torch.Tensor, reference: torch.Tensor, venc: torch.Tensor
) -> torch.Tensor:
    """Decoded-velocity error (m/s), ``[B, n_dir, T, *spatial]``, against reference images.

    Both decodes carry the same background phase, so wrapping their difference
    cancels it exactly: no background fit, and no polynomial order to keep in step
    with the acquisition. ``venc`` is per sample, ``[B, n_dir]``.
    """
    d_pred = phase_difference(images[:, 1:], images[:, :1])
    d_ref = phase_difference(reference[:, 1:], reference[:, :1])
    return wrap_phase(d_pred - d_ref) * venc.reshape(*venc.shape, *[1] * (d_pred.ndim - 2)) / math.pi


class FlowVolumeAccumulator:
    """Per-subject slice store with streaming volume metrics."""

    def __init__(self, projection_weight_mm2: float | None = None, *, moving: bool = False) -> None:
        #: The masks have a phase axis before the spatial ones (``core.flow_masks``).
        self._moving = moving
        self._projection_weight = projection_weight_mm2
        self._metrics = {
            "divergence_normalised": NormalisedDivergence(),
            "mass_conservation": ConsistencyOfMass(),
            "velocity_rmse_roi_volume": VelocityRMSEROI(),
            "net_flow_error": NetFlowError(),
        }
        self.reset()

    def reset(self) -> None:
        self._open: dict[str, dict[str, Any]] = {}
        self._scores: dict[str, list[torch.Tensor]] = defaultdict(list)

    def add(
        self,
        subject_ids: list[str],
        slice_index: torch.Tensor,
        n_slices: torch.Tensor,
        voxel_size_mm: torch.Tensor,
        fields: dict[str, torch.Tensor | None],
    ) -> None:
        """Store one batch of slices; ``voxel_size_mm`` is ``[B, 3]`` and ``fields``
        holds ``_SLICE_FIELDS`` batched on dim 0.

        ``slice_index`` / ``n_slices`` are read on the host: they index Python
        dicts, once per validation batch.
        """
        for b, (sid, x, n) in enumerate(
            zip(subject_ids, slice_index.tolist(), n_slices.tolist(), strict=True)
        ):
            entry = self._open.setdefault(
                sid, {"n": int(n), "voxel_size_mm": voxel_size_mm[b], "slices": {}}
            )
            entry["slices"][int(x)] = {
                k: (v[b] if v is not None else None) for k, v in fields.items()
            }
            if len(entry["slices"]) == entry["n"]:
                self._score(self._open.pop(sid))

    def _score(self, entry: dict[str, Any]) -> None:
        ordered = [entry["slices"][x] for x in range(entry["n"])]
        if ordered[0]["velocity"] is None:
            return  # no reference velocity to correct against: nothing to score

        def stack(key: str, dim: int) -> torch.Tensor | None:
            if ordered[0][key] is None:
                return None
            return torch.stack([s[key] for s in ordered], dim=dim)

        velocity = stack("velocity", 2)[None]  # [1, n_dir, T, X, H, W]
        truth = stack("velocity_true", 2)
        ctx = MetricContext(
            voxel_size_mm=entry["voxel_size_mm"],
            foreground_mask=stack("vessel_mask", 0 + self._moving),
            inlet_mask=stack("inlet_mask", 1 + self._moving),
            outlet_mask=stack("outlet_mask", 1 + self._moving),
            flow_masks_move=self._moving,
        )
        # At a wall or a cut end the difference is a step of the lumen, which the true velocity has too.
        lumen = ctx.foreground_mask
        inner = ctx if lumen is None else replace(ctx, foreground_mask=interior(lumen))
        variants = [("", velocity)]
        if self._projection_weight is not None:
            projected = soft_leray_projection(
                velocity, entry["voxel_size_mm"].tolist(), self._projection_weight
            )
            variants.append((PROJECTED_SUFFIX, projected))
        for suffix, field in variants:
            for name, metric in self._metrics.items():
                if name in _AGAINST_TRUTH and truth is None:
                    continue
                try:
                    roi = inner if name == "divergence_normalised" else ctx
                    args = (field, truth[None]) if name in _AGAINST_TRUTH else (field,)
                    self._scores[name + suffix].append(metric(*args, context=roi).detach())
                except MetricNotApplicableError:
                    # Declared not-applicable on this subject (no inflow plane, a still
                    # field): the metric is absent for it, never a fabricated value.
                    continue

    def finalize(self) -> dict[str, float]:
        """Mean of each volume metric over the subjects that defined it, as ``val_<name>``."""
        if self._open:
            partial = {sid: f"{len(e['slices'])}/{e['n']}" for sid, e in self._open.items()}
            self.reset()
            raise RuntimeError(
                f"validation ended with incomplete flow subjects {partial} (slices seen / "
                "slices per subject). A validation cap (validation.loader.num_batches / "
                "num_samples) or a sharded loader cut a volume; volume metrics need every slice."
            )
        out = {f"val_{k}": float(torch.stack(v).mean()) for k, v in self._scores.items() if v}
        self.reset()
        return out


__all__ = ["PROJECTED_SUFFIX", "FlowVolumeAccumulator", "velocity_error"]

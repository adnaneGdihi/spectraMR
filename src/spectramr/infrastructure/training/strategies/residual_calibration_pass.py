"""Stage A calibration pass: per-batch sums around the single-call mean, then the artifact.

Runs under ``validation.sampling.residual.calibrate`` (``spectramr infer --calibrate-residual``),
validate-only, on the calibration split. The support comes from A3's ``calibration_support``
(A2's cells, gate and free bins at unit kappa), so it is the support a draw later uses; ``U`` is
A3's analytic ``unit_spread_matrix`` in the scoring frame, never a Monte Carlo of the draw.
Jackknife groups are subjects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.nr_consistency import _as_complex_image

# Module bindings read at call time (see residual_ensemble_seam): the calibration package
# imports models.diffusion, whose kspace_process imports this package.
from spectramr.infrastructure.calibration import residual_calibration as artifact_io

#: What one jackknife group is on a real split: slices of one subject share it.
GROUPING_UNIT = "subject"


@dataclass(frozen=True)
class CalibrationRung:
    """One batch's support and identities, in the generator's (model) units and basis."""

    cells: Tensor  # [B, H, W] long, -1 closed
    free: Tensor  # [B, H, W] bool at unit kappa
    mask: Tensor  # [B, 1, H, W]
    smaps: Tensor  # [B, C, H, W] complex, the maps a draw would use
    noise_sigma: Tensor  # [B] model units
    contrast: list[str]
    group: list[str]
    accel: float


class ResidualCalibrationPass:
    """Accumulates the sums of every rung of a pass and fits the artifact at its end."""

    def __init__(
        self, key: artifact_io.CalibrationKey, checkpoint: str | Path, index_path: str
    ) -> None:
        self.key = key
        self.path = artifact_io.calibration_path(checkpoint)
        self.index_path = index_path
        self.total: dict[str, dict[str, Tensor]] = {}
        self.rows = 0

    def support(
        self,
        *,
        measurement: Tensor,
        mask: Tensor,
        full_kspace: Tensor,
        smaps: Tensor,
        noise_sigma: Tensor,
        line_dim: int,
        contrast: list[str],
        group: list[str],
        accel: float,
    ) -> CalibrationRung:
        """The rung's cells and free bins, built where the draw builds them."""
        from spectramr.infrastructure.calibration.residual_calibration_sums import (
            calibration_support,
        )

        mask = (mask.real if torch.is_complex(mask) else mask).amax(dim=1, keepdim=True)
        cells, free = calibration_support(
            mask,
            acquirable_bins(_as_complex_image(full_kspace)),
            _as_complex_image(measurement),
            noise_sigma,
            line_dim=line_dim,
            gap_edges=self.key.gap_edges,
            gate_tau=self.key.gate_tau,
        )
        return CalibrationRung(cells, free, mask, smaps, noise_sigma, contrast, group, accel)

    def add(
        self,
        rung: CalibrationRung,
        *,
        mu: Tensor,
        heldout: dict[str, Tensor],
        to_scoring_basis: Callable[[Tensor, Tensor], Tensor],
        noise_factor: Tensor,
    ) -> None:
        """Add one rung's sums. ``mu`` and ``heldout`` are on the metrics' seams already.

        ``to_scoring_basis(t, rows)`` maps a model-basis coil tensor of those batch rows to the
        scoring frame (basis and scale), as the members cross it. ``noise_factor`` is one
        repetition's ``[B, C, C]`` noise in that frame, which the sigma check reads.
        """
        from spectramr.infrastructure.calibration.residual_calibration_sums import (
            add_sums,
            cell_calibration_sums,
            unit_spread_matrix,
        )

        if "heldout_a" not in heldout or "heldout_b" not in heldout:
            raise RuntimeError(
                "the residual calibration pass fits against the held-out repetitions, and this "
                "batch carries none (data.emit_heldout_repetitions)."
            )
        # Rows of an uncalibrated contrast (FLAIR) leave before anything is computed or keyed.
        rows = [i for i, c in enumerate(rung.contrast) if c in self.key.contrasts]
        if not rows:
            return
        idx = torch.tensor(rows, device=rung.cells.device)
        unit = unit_spread_matrix(
            rung.smaps[idx],
            rung.cells[idx],
            rung.free[idx],
            rung.noise_sigma.reshape(-1)[idx],
            gap_edges=self.key.gap_edges,
            to_scoring_basis=lambda t: to_scoring_basis(t, idx),
        )
        on = idx.to(mu.device)
        present = heldout.get("heldout_b_present")
        # The per-coil noise power the repetitions carry, as check_noise_factor reads it:
        # sum diag(F F^H) / C, so the sigma check is 1 in any coil basis, not tr(Sigma) / C.
        factor = noise_factor.to(mu.device)[on]
        sigma = (factor.abs().square().sum(dim=(-2, -1)) / factor.shape[-1]).sqrt()
        sums = cell_calibration_sums(
            _as_complex_image(mu)[on],
            _as_complex_image(heldout["heldout_a"])[on],
            _as_complex_image(heldout["heldout_b"])[on],
            unit,
            rung.mask[idx],
            rung.free[idx],
            rung.cells[idx],
            sigma,
            contrast=[rung.contrast[i] for i in rows],
            group=[rung.group[i] for i in rows],
            accel=rung.accel,
            gap_edges=self.key.gap_edges,
            present=None if present is None else present.reshape(-1)[on],
        )
        add_sums(self.total, sums)
        self.rows += len(rows)

    def finish(self) -> Path:
        """Fit and write the artifact beside the checkpoint (one host sync for every sum)."""
        from spectramr.infrastructure.calibration.residual_calibration_fit import (
            fit_residual_calibration,
        )
        from spectramr.infrastructure.calibration.residual_calibration_sums import finalize_sums

        if not self.total:
            raise ValueError(
                f"the calibration pass scored no {sorted(self.key.contrasts)} slice; nothing to fit."
            )
        calibration = fit_residual_calibration(
            finalize_sums(self.total),
            self.key,
            calibration_index_path=self.index_path,
            grouping_unit=GROUPING_UNIT,
        )
        return artifact_io.save_residual_calibration(calibration, self.path)


def calibration_index_of(config: Any) -> str:
    """The calibration manifest of a pass: the split's validation manifest (see ``test_split``)."""
    return str(config.data.source.validation_index_path)


__all__ = [
    "GROUPING_UNIT",
    "CalibrationRung",
    "ResidualCalibrationPass",
    "calibration_index_of",
]

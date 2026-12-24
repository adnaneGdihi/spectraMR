r"""NNLS fit of the Stage A kappa table from pass-pooled calibration sums.

The coil-map multiply leaks a cell's draw into neighbouring gap buckets (they are 1-2 lines
wide; realistic maps spread 3-5 bins along PE), so the per-cell ratio
:math:`\sum\text{cross}/\sum\text{unit}` is biased. Per contrast and R the sums carry the
cross-cell unit-spread matrix :math:`U_{oi}` (energy landing in open cell ``o`` from a unit draw
restricted to cell ``i``) and the cross vector, and

.. math::

    \hat\kappa = \arg\min_{\kappa\ge 0}\;\|U_{AA}\,\kappa - \text{cross}_A\|_2,

over the active cells :math:`A`: closed cells (fewer than :data:`MIN_CELL_SLICES` slices, no
unit spread) never deliver energy in production, so they are dropped as rows and columns before
the fit. A cell NNLS sets to 0 is closed as ``nnls_zero``.

A kappa the data do not identify is closed, not refused: its delete-one-group jackknife standard
error ``SE_c = sqrt((n-1)/n sum_b (kappa_(-b),c - mean_c)^2)`` (unconstrained least squares over
every fitted cell, so a boundary NNLS solution cannot hide a collinear pair) over kappa above
:data:`MAX_REL_SE` closes the cell as ``kappa_uncertain``; a closed cell delivers mu there,
which cannot fabricate. Two stages, one owner each: identifiability is DECIDED on the joint fit
(closed cells stay in as nuisance columns, ``kappa_joint`` stamped as a diagnostic), and the
DELIVERED kappa solves ``U_DD kappa_D = cross_D`` over the delivered cells only, because a closed
cell draws nothing and its leakage into the delivered bins is gone at draw time; draw-time spread
then equals cross on the calibration split. A cell either NNLS holds at 0 is closed
``nnls_zero`` and the rest re-solved. The delivered refit absorbs the closed cells' leakage and
with it their variance, so its own jackknife SE is gated on :data:`MAX_REL_SE` the same way
(closing ``kappa_uncertain`` and re-solving until every delivered cell passes); ``kappa_se`` is
that delivered SE, ``kappa_se_joint`` the joint one. ``cond(U_AA)`` of the final
active set above :data:`MAX_FIT_COND` still refuses the fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import nnls

from spectramr.infrastructure.calibration.residual_calibration import (
    MAX_FIT_COND,
    MAX_REL_SE,
    MIN_CELL_SLICES,
    MIN_JACKKNIFE_GROUPS,
    SIGMA_PARTS,
    SUM_PARTS,
    UNIT_PART,
    CalibrationKey,
    ResidualCalibration,
)
from spectramr.models.diffusion.null_space_residual import cell_label, open_cells
from spectramr.models.diffusion.residual_scales import kappa_key

__all__ = ["KAPPA_UNCERTAIN", "NNLS_ZERO", "fit_residual_calibration"]

NNLS_ZERO = "nnls_zero"
KAPPA_UNCERTAIN = "kappa_uncertain"


def _check_sum_keys(sums: Mapping[str, float], key: CalibrationKey) -> None:
    cells = set(key.cell_keys())
    labels = {cell_label(c, key.gap_edges) for c in open_cells(key.gap_edges)}
    unknown = []
    for name in sums:
        head, _, part = name.rpartition("|")
        if head.startswith("sigma|"):
            ok = part in SIGMA_PARTS
        elif part.startswith(UNIT_PART):
            ok = head in cells and part[len(UNIT_PART) :] in labels
        else:
            ok = head in cells and part in SUM_PARTS
        if not ok:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"calibration sums carry {len(unknown)} key(s) outside the CalibrationKey "
            f"(contrasts {key.contrasts}, R {key.accelerations}): {sorted(unknown)[:8]}"
        )


def _block(sums: Mapping[str, float], keys: list[str], labels: list[str]) -> tuple[Any, Any]:
    """``(U, cross)`` of one contrast x R block."""
    unit = np.array([[float(sums.get(f"{o}|{UNIT_PART}{i}", 0.0)) for i in labels] for o in keys])
    return unit, np.array([float(sums.get(f"{k}|cross", 0.0)) for k in keys])


def _solve(unit: Any, cross: Any, active: list[int]) -> Any:
    return nnls(unit[np.ix_(active, active)], cross[active])[0]


def _lstsq(unit: Any, cross: Any, active: list[int]) -> Any:
    return np.linalg.lstsq(unit[np.ix_(active, active)], cross[active], rcond=None)[0]


def _jackknife_se(leave_out: list[tuple[Any, Any]], cells: list[int]) -> Any:
    """Delete-one-group SE of the unconstrained solve over ``cells``."""
    n = len(leave_out)
    jack = np.stack([_lstsq(u, c, cells) for u, c in leave_out])
    return np.sqrt((n - 1) / n * ((jack - jack.mean(axis=0)) ** 2).sum(axis=0))


def _nnls_dropping_zeros(
    unit: Any, cross: Any, cells: list[int], keys: list[str], closed: dict[str, str]
) -> tuple[list[int], Any]:
    """NNLS over ``cells``; a cell held at 0 is closed ``nnls_zero`` and the rest re-solved."""
    for _ in range(len(keys) + 1):  # each pass drops at least one cell or stops
        if not cells:
            return cells, np.zeros(0)
        solution = _solve(unit, cross, cells)
        zero = [i for j, i in enumerate(cells) if solution[j] <= 0]
        if not zero:
            return cells, solution
        closed.update(dict.fromkeys((keys[i] for i in zero), NNLS_ZERO))
        cells = [i for i in cells if i not in zero]
    return cells, _solve(unit, cross, cells)


def _fit_block(
    groups: Sequence[Mapping[str, float]],
    total: Mapping[str, float],
    keys: list[str],
    labels: list[str],
    out: dict[str, dict],
) -> tuple[float, dict[str, float]]:
    """Fit one contrast x R block; fills ``out`` and returns ``(cond, delivered kappa)``."""
    unit, cross = _block(total, keys, labels)
    leave_out = [_block(g, keys, labels) for g in groups]
    leave_out = [(unit - u, cross - c) for u, c in leave_out]
    active = []
    for i, k in enumerate(keys):
        slices = out["slices"][k]
        if slices < MIN_CELL_SLICES:
            out["closed"][k] = f"{slices} slice(s) < MIN_CELL_SLICES={MIN_CELL_SLICES}"
        elif unit[:, i].sum() <= 0 or unit[i, i] <= 0:
            out["closed"][k] = "no unit spread on the free bins"
        else:
            active.append(i)
    kappa = dict.fromkeys(keys, 0.0)
    if not active:
        return float("nan"), kappa
    # Decide: identifiability on the joint fit. SE from the unconstrained solve over every fitted
    # cell, since a constrained jackknife sticks to one NNLS boundary in every replicate.
    fitted = list(active)
    se_of = dict(zip(fitted, _jackknife_se(leave_out, fitted), strict=True))
    out["se_joint"].update({keys[i]: float(v) for i, v in se_of.items()})
    active, joint = _nnls_dropping_zeros(unit, cross, active, keys, out["closed"])
    if not active:
        return float("nan"), kappa
    sub = unit[np.ix_(active, active)]
    cond = float(np.linalg.cond(sub))
    if not np.isfinite(cond) or cond > MAX_FIT_COND:
        raise ValueError(
            f"cross-cell unit spread is ill-conditioned (cond {cond:.3g} > MAX_FIT_COND="
            f"{MAX_FIT_COND:g}) over {[keys[i] for i in active]}; no artifact is written."
        )
    delivered = []
    for j, i in enumerate(active):
        out["joint"][keys[i]] = float(joint[j])
        if se_of[i] > MAX_REL_SE * joint[j]:
            out["closed"][keys[i]] = f"{KAPPA_UNCERTAIN}: SE/kappa {se_of[i] / joint[j]:.3g}"
        else:
            delivered.append(i)
    # Deliver: a closed cell draws nothing, so its leakage into the delivered bins is gone at
    # draw time. Solving U_DD kappa_D = cross_D makes the draw-time spread equal cross there.
    # The refit inherits the closed cells' variance, so it passes the same SE gate on its own.
    for _ in range(len(keys) + 1):  # each pass closes at least one cell or stops
        delivered, solution = _nnls_dropping_zeros(unit, cross, delivered, keys, out["closed"])
        if not delivered:
            break
        se = _jackknife_se(leave_out, delivered)
        uncertain = [j for j in range(len(delivered)) if se[j] > MAX_REL_SE * solution[j]]
        for j in uncertain:
            ratio = se[j] / solution[j]
            out["closed"][keys[delivered[j]]] = f"{KAPPA_UNCERTAIN}: delivered SE/kappa {ratio:.3g}"
        if not uncertain:
            out["se"].update({keys[i]: float(se[j]) for j, i in enumerate(delivered)})
            break
        delivered = [i for j, i in enumerate(delivered) if j not in uncertain]
    if delivered:
        sub = unit[np.ix_(delivered, delivered)]
        residual = sub @ solution - cross[delivered]
        for j, i in enumerate(delivered):
            out["residual"][keys[i]] = float(residual[j] / sub[j, j])
            kappa[keys[i]] = float(solution[j])
    return cond, kappa


def fit_residual_calibration(
    groups: Mapping[str, Mapping[str, float]],
    key: CalibrationKey,
    *,
    calibration_index_path: str,
    grouping_unit: str,
) -> ResidualCalibration:
    """kappa per cell by NNLS on the unit-spread matrix; an explicit entry for every open cell.

    ``groups`` maps each jackknife group to its sums. A group must be independent of the others
    (``grouping_unit``, declared by the caller, is ``"subject"`` for a real split: slices of one
    subject are correlated, and splitting them across groups understates the SE). At least
    :data:`MIN_JACKKNIFE_GROUPS` distinct groups are required.
    """
    if not isinstance(calibration_index_path, str) or not calibration_index_path:
        raise ValueError("calibration_index_path must name the calibration manifest.")
    if not isinstance(grouping_unit, str) or not grouping_unit:
        raise ValueError("grouping_unit must name what a jackknife group is (e.g. 'subject').")
    if len(groups) < MIN_JACKKNIFE_GROUPS:
        raise ValueError(
            f"calibration split too small: {len(groups)} distinct jackknife group(s) "
            f"({grouping_unit}) < MIN_JACKKNIFE_GROUPS={MIN_JACKKNIFE_GROUPS}."
        )
    sums: dict[str, float] = {}
    for group in groups.values():
        _check_sum_keys(group, key)
        for name, value in group.items():
            sums[name] = sums.get(name, 0.0) + float(value)
    labels = [cell_label(c, key.gap_edges) for c in open_cells(key.gap_edges)]
    out: dict[str, dict] = {
        "closed": {}, "residual": {}, "slices": {}, "se": {}, "se_joint": {}, "joint": {}
    }  # fmt: skip
    kappa: dict[str, float] = {}
    slope: dict[str, float] = {}
    cond: dict[str, float] = {}
    for name in key.contrasts:
        for accel in key.accelerations:
            keys = [kappa_key(label, name, accel) for label in labels]
            for k in keys:
                out["slices"][k] = int(float(sums.get(f"{k}|slices", 0.0)))
                mm = float(sums.get(f"{k}|mm", 0.0))
                if mm > 0:
                    slope[k] = float(sums.get(f"{k}|ma", 0.0)) / mm
            block_cond, block = _fit_block(list(groups.values()), sums, keys, labels, out)
            kappa.update(block)
            if np.isfinite(block_cond):
                cond[kappa_key("U", name, accel)] = block_cond
    if not any(v > 0 for v in kappa.values()):
        shown = "; ".join(f"{k}: {r}" for k, r in sorted(out["closed"].items())[:6])
        raise ValueError(
            f"every calibration cell closed ({len(out['closed'])} of {len(kappa)}), so the "
            f"artifact would deliver mu everywhere; no artifact is written. {shown}"
        )
    sigma: dict[str, float] = {}
    for name, noise in sums.items():
        if name.startswith("sigma|") and name.endswith("|noise") and noise > 0:
            stem = name[len("sigma|") : -len("|noise")]
            sigma[stem] = float(sums.get(f"sigma|{stem}|diff2", 0.0)) / (2.0 * float(noise))
    return ResidualCalibration(
        key=key,
        kappa=kappa,
        kappa_joint=out["joint"],
        closed_reason=out["closed"],
        mu_slope=slope,
        sigma_check=sigma,
        slices=out["slices"],
        fit_cond=cond,
        fit_residual=out["residual"],
        kappa_se=out["se"],
        kappa_se_joint=out["se_joint"],
        max_rel_se=MAX_REL_SE,
        jackknife_groups=len(groups),
        grouping_unit=grouping_unit,
        min_cell_slices=MIN_CELL_SLICES,
        calibration_index_path=calibration_index_path,
    )

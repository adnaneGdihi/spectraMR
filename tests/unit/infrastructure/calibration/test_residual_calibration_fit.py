"""NNLS fit of the kappa table on hand-built sums: closure, refit, conditioning, explicit 0."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.infrastructure.calibration.residual_calibration import (
    MAX_REL_SE,
    MIN_CELL_SLICES,
    MIN_JACKKNIFE_GROUPS,
    UNIT_PART,
    CalibrationKey,
)
from spectramr.infrastructure.calibration.residual_calibration_fit import (
    KAPPA_UNCERTAIN,
    NNLS_ZERO,
    fit_residual_calibration,
)
from spectramr.models.diffusion.residual_scales import CalibratedGaussianScale

EDGES = (1, 2, 4)


def _key(**changes) -> CalibrationKey:
    base = {
        "checkpoint_sha256": "ab" * 32,
        "horizon": 8,
        "contrasts": ("T1",),
        "accelerations": (8.0,),
        "gap_edges": EDGES,
        "num_coils": 4,
        "coil_basis": "raw",
        "gate_tau": 1.0,
        "mask_family": "equispaced",
        "matrix_size": (128, 128),
    }
    return CalibrationKey(**{**base, **changes})


def _label(cell_key: str) -> str:
    return "/".join(cell_key.split("/")[:2])


def _sums(key, unit: np.ndarray, kappa: np.ndarray, slices=None) -> dict[str, float]:
    """``cross = U kappa`` exactly, for one contrast x R block."""
    cells = key.cell_keys()
    cross = unit @ kappa
    sums: dict[str, float] = {}
    for o, cell in enumerate(cells):
        n = 40.0 if slices is None else float(slices[o])
        sums.update({f"{cell}|cross": float(cross[o]), f"{cell}|slices": n})
        sums.update({f"{cell}|ma": 0.9, f"{cell}|mm": 1.0})
        for i, source in enumerate(cells):
            if unit[o, i]:
                sums[f"{cell}|{UNIT_PART}{_label(source)}"] = float(unit[o, i])
    return sums


def _coupled(n: int, leak: float = 0.3) -> np.ndarray:
    """Diagonal 1 with ``leak`` to each neighbour, the shape the map convolution gives."""
    return np.eye(n) + leak * (np.eye(n, k=1) + np.eye(n, k=-1))


def _fit(key, sums, groups: int = 8):
    """``groups`` identical jackknife groups: every standard error is 0."""
    split = {f"sub-{i}": {k: v / groups for k, v in sums.items()} for i in range(groups)}
    return fit_residual_calibration(
        split, key, calibration_index_path="cal.json", grouping_unit="subject"
    )


def test_a_coupled_system_is_solved_exactly():
    key = _key()
    n = len(key.cell_keys())
    truth = np.linspace(0.5, 4.0, n)
    calibration = _fit(key, _sums(key, _coupled(n), truth))
    np.testing.assert_allclose([calibration.kappa[k] for k in key.cell_keys()], truth, rtol=1e-9)
    assert calibration.fit_cond["U/T1/R8"] == pytest.approx(np.linalg.cond(_coupled(n)))
    assert max(abs(v) for v in calibration.fit_residual.values()) < 1e-9
    assert calibration.mu_slope[key.cell_keys()[0]] == pytest.approx(0.9)


def test_a_closed_column_is_dropped_and_the_rest_refitted():
    """A cell with too few slices delivers nothing in production, so it leaves the system."""
    key = _key()
    n = len(key.cell_keys())
    unit, truth = _coupled(n), np.linspace(0.5, 4.0, n)
    slices = [40] * n
    slices[3] = MIN_CELL_SLICES - 1
    calibration = _fit(key, _sums(key, unit, truth, slices))
    closed = key.cell_keys()[3]
    assert calibration.kappa[closed] == 0.0
    assert calibration.closed_reason[closed].startswith(f"{MIN_CELL_SLICES - 1} slice(s)")
    keep = [i for i in range(n) if i != 3]
    cross = unit @ truth
    expected = np.linalg.solve(unit[np.ix_(keep, keep)], cross[keep])
    np.testing.assert_allclose([calibration.kappa[key.cell_keys()[i]] for i in keep], expected)


def test_a_cell_nnls_holds_at_zero_is_closed_with_its_reason():
    key = _key()
    n = len(key.cell_keys())
    truth = np.full(n, 1.0)
    sums = _sums(key, np.eye(n), truth)
    sums[f"{key.cell_keys()[2]}|cross"] = -0.5
    calibration = _fit(key, sums)
    assert calibration.kappa[key.cell_keys()[2]] == 0.0
    assert calibration.closed_reason[key.cell_keys()[2]] == NNLS_ZERO


def test_an_ill_conditioned_unit_spread_is_refused():
    key = _key()
    n = len(key.cell_keys())
    unit = np.ones((n, n)) + 1e-6 * np.eye(n)
    with pytest.raises(ValueError, match="ill-conditioned"):
        _fit(key, _sums(key, unit, np.ones(n)))


def test_every_open_cell_gets_an_explicit_entry_the_provider_accepts():
    key = _key(contrasts=("T1", "T2"), accelerations=(4.0, 8.0))
    sums = {}
    for name in key.contrasts:
        for accel in key.accelerations:
            sub = _key(contrasts=(name,), accelerations=(accel,))
            sums.update(_sums(sub, np.eye(9), np.ones(9)))
    first = key.cell_keys()[0]
    sums = {k: v for k, v in sums.items() if not k.startswith(f"{first}|")}
    calibration = _fit(key, sums)
    assert set(calibration.kappa) == set(key.cell_keys())
    assert calibration.kappa[first] == 0.0
    provider = CalibratedGaussianScale(calibration.kappa, key.gap_edges)
    for name in key.contrasts:
        for accel in key.accelerations:
            provider.scale(
                None, torch.zeros(1, 4, 4, dtype=torch.long), [name], accel, torch.ones(1)
            )


def test_sigma_check_is_half_the_repetition_difference_over_the_noise():
    key = _key()
    sums = {**_sums(key, np.eye(9), np.ones(9)), "sigma|mid1/T1/R8|diff2": 3.0}
    sums.update({"sigma|mid1/T1/R8|noise": 1.5, "sigma|outer/T1/R8|noise": 0.0})
    assert _fit(key, sums).sigma_check == {"mid1/T1/R8": pytest.approx(1.0)}


@pytest.mark.parametrize("extra", ["mid1/gap0/T2/R8|cross", "mid1/gap0/T1/R8|unit<-outer/gap0"])
def test_sums_outside_the_key_are_refused(extra):
    key = _key()
    with pytest.raises(ValueError, match="outside the CalibrationKey"):
        _fit(key, {**_sums(key, np.eye(9), np.ones(9)), extra: 1.0})


def test_fewer_jackknife_groups_than_the_floor_are_refused():
    key = _key()
    with pytest.raises(ValueError, match="calibration split too small"):
        _fit(key, _sums(key, np.eye(9), np.ones(9)), groups=MIN_JACKKNIFE_GROUPS - 1)


def test_an_unidentifiable_pair_is_closed_and_every_other_cell_delivered():
    """The planted case: cells 4 and 5 have (almost) the same unit-spread column."""
    key = _key()
    cells = key.cell_keys()
    unit = _coupled(9)
    unit[:, 5] = unit[:, 4]
    unit[5, 5] += 0.02
    rng = np.random.default_rng(0)
    groups = {}
    for subject in range(16):
        group = _sums(key, unit / 16, np.ones(9), slices=[5] * 9)
        for cell in cells:
            group[f"{cell}|cross"] += rng.normal(0.0, 0.01)
        groups[f"sub-{subject}"] = group
    calibration = fit_residual_calibration(
        groups, key, calibration_index_path="cal.json", grouping_unit="subject"
    )
    assert set(calibration.closed_reason) == {cells[4], cells[5]}
    for cell in (cells[4], cells[5]):
        assert calibration.closed_reason[cell].startswith((KAPPA_UNCERTAIN, NNLS_ZERO))
        assert calibration.kappa[cell] == 0.0
    assert any(r.startswith(KAPPA_UNCERTAIN) for r in calibration.closed_reason.values())
    for i in (0, 1, 2, 3, 6, 7, 8):
        assert calibration.kappa_joint[cells[i]] == pytest.approx(1.0, rel=0.15), cells[i]
        assert calibration.kappa[cells[i]] > 0


def test_the_grouping_is_stamped():
    key = _key()
    calibration = _fit(key, _sums(key, np.eye(9), np.ones(9)), groups=12)
    assert (calibration.jackknife_groups, calibration.grouping_unit) == (12, "subject")


def test_the_delivered_kappa_reproduces_cross_without_a_closed_neighbour():
    """Cell 4 is unidentified (noisy cross) and closed; the joint fit keeps it as a nuisance
    column and stays near the truth, while the delivered kappa absorbs its leak so that the
    delivered cells' draw-time spread equals cross."""
    key = _key()
    cells = key.cell_keys()
    unit = _coupled(9)
    rng = np.random.default_rng(1)
    groups = {}
    for subject in range(16):
        group = _sums(key, unit / 16, np.ones(9))
        group[f"{cells[4]}|cross"] += rng.normal(0.0, 0.05)
        groups[f"sub-{subject}"] = group
    calibration = fit_residual_calibration(
        groups, key, calibration_index_path="cal.json", grouping_unit="subject"
    )
    assert set(calibration.closed_reason) == {cells[4]}
    delivered = [i for i in range(9) if i != 4]
    kappa = np.array([calibration.kappa[cells[i]] for i in delivered])
    cross = np.array([sum(g[f"{cells[i]}|cross"] for g in groups.values()) for i in delivered])
    np.testing.assert_allclose(unit[np.ix_(delivered, delivered)] @ kappa, cross, rtol=1e-9)
    assert calibration.kappa[cells[3]] > calibration.kappa_joint[cells[3]]


def test_a_delivered_kappa_its_own_jackknife_cannot_identify_is_closed():
    """PLANTED: cell 1's kappa varies by subject and leaks into cell 0. The joint fit pins cell 0
    (SE 0) and closes cell 1; the delivered refit of cell 0 absorbs that leak and its variance,
    and was delivered on the joint SE."""
    key = _key()
    cells = key.cell_keys()
    unit = np.eye(9)
    unit[0, 1] = unit[1, 0] = 0.5
    rng = np.random.default_rng(3)
    groups = {}
    for subject in range(16):
        truth = np.ones(9)
        truth[1] = 1.0 + rng.normal(0.0, 2.0)
        groups[f"sub-{subject}"] = _sums(key, unit / 16, truth)
    calibration = fit_residual_calibration(
        groups, key, calibration_index_path="cal.json", grouping_unit="subject"
    )
    assert calibration.closed_reason[cells[1]].startswith((KAPPA_UNCERTAIN, NNLS_ZERO))
    assert calibration.kappa[cells[0]] == 0.0
    assert calibration.closed_reason.get(cells[0], "").startswith(f"{KAPPA_UNCERTAIN}: delivered")
    assert calibration.kappa_se_joint[cells[0]] < 1e-9 and cells[0] not in calibration.kappa_se
    for cell in cells[2:]:
        assert calibration.kappa[cell] == pytest.approx(1.0)
        assert calibration.kappa_se[cell] <= MAX_REL_SE * calibration.kappa[cell]


def test_a_fit_that_closes_every_cell_writes_no_artifact():
    key = _key()
    n = len(key.cell_keys())
    with pytest.raises(ValueError, match="every calibration cell closed"):
        _fit(key, _sums(key, _coupled(n), np.ones(n), [MIN_CELL_SLICES - 1] * n))

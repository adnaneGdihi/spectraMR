"""Planted masks against the ``sampling`` a solver row declares."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.validation.witness.checks import classical_recon_masks as crm
from tests.unit.infrastructure.validation.witness.checks.test_classical_recon_checks import _GRAPPA

_IRREGULAR = crm.DrawnMask(
    "undersampling", "cartesian_1d", 5.0, 0.08, "sampling_pattern", "base_acceleration"
)
_LATTICE = crm.DrawnMask(
    "undersampling", "equispaced", 5.0, 0.08, "sampling_pattern", "base_acceleration"
)


@pytest.mark.parametrize(
    ("pattern", "found"),
    [
        ("equispaced", 1),
        ("random_cartesian", 1),
        ("variable_density_1d", 1),
        ("cartesian_1d", 1),
        ("sle_kappa", 0),
        ("poisson_disk", 0),
    ],
)
def test_every_line_mask_and_no_point_mask_is_held_to_r_against_the_coils(
    pattern: str, found: int
) -> None:
    mask = _IRREGULAR._replace(pattern=pattern)
    meta = {**_GRAPPA, "sampling": "any"}
    assert len(crm.mask_defects([mask], meta, 4)) == found
    assert crm.mask_defects([mask], meta, 5) == []


@pytest.mark.parametrize("method", ["spirit", "spirit_pocs", "l1_spirit", "pruno"])
def test_planted_random_lines_past_the_coils_for_a_calibrated_method(method: str) -> None:
    solvers = pytest.importorskip("spectramr_io.solvers", reason="rows NOT TESTED: no solvers")
    if method not in solvers.list_solvers():
        pytest.skip(f"{method} NOT TESTED: the installed spectramr_io has no such solver")
    mask = _IRREGULAR._replace(key="transforms", acceleration=8.0, acceleration_field="r")
    [(key, message)] = crm.mask_defects([mask], solvers.solver_meta(method), 4)
    assert key == "transforms.r" and "R = 8 on 4 coils" in message
    assert crm.mask_defects([mask], solvers.solver_meta(method), 8) == []


@pytest.mark.parametrize("mask", [_LATTICE, _IRREGULAR])
def test_planted_a_half_scan_method_on_a_mask_the_loader_draws(mask) -> None:
    """Partial Fourier needs a one-sided block; a two-sided mask would pass and then not solve."""
    meta = {**_GRAPPA, "sampling": "partial_fourier", "quality": []}
    [(key, message)] = crm.mask_defects([mask], meta, 4)
    assert key == "undersampling.sampling_pattern" and "one-sided" in message


@pytest.mark.parametrize("sampling", ["lattice", "lattice_with_calibration"])
def test_planted_a_lattice_method_on_an_irregular_mask(sampling: str) -> None:
    meta = {**_GRAPPA, "sampling": sampling, "quality": []}
    [(key, message)] = crm.mask_defects([_IRREGULAR], meta, 4)
    assert key == "undersampling.sampling_pattern" and "regular line lattice" in message
    assert crm.mask_defects([_LATTICE], meta, 4) == []


def test_planted_a_uniform_method_on_a_centre_block_or_irregular_lines() -> None:
    meta = {**_GRAPPA, "sampling": "uniform", "quality": []}
    bare = _LATTICE._replace(center_fraction=0.0)
    assert crm.mask_defects([bare], meta, 4) == []
    [(key, message)] = crm.mask_defects([_LATTICE], meta, 4)
    assert key == "undersampling.center_fraction" and "no others" in message
    [(key, _)] = crm.mask_defects([_IRREGULAR._replace(center_fraction=0.0)], meta, 4)
    assert key == "undersampling.sampling_pattern"


def test_a_lattice_method_without_calibration_needs_no_centre_block() -> None:
    bare = _LATTICE._replace(center_fraction=0.0)
    meta = {**_GRAPPA, "sampling": "lattice", "quality": []}
    assert crm.mask_defects([bare], meta, 4) == []
    [(key, _)] = crm.mask_defects([bare], {**meta, "sampling": "with_calibration"}, 4)
    assert key == "undersampling.center_fraction"

"""Stage A residual scale registry and the ``calibrated_gaussian`` provider."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from spectramr.core.metrics.ring_power import RING_PARTITION
from spectramr.models.diffusion import residual_scales
from spectramr.models.diffusion.null_space_residual import cell_label, open_cells
from spectramr.models.diffusion.residual_scales import (
    RESIDUAL_SCALES,
    ResidualScale,
    kappa_key,
    register_residual_scale,
    resolve_residual_scale,
)

EDGES = (1, 2, 4)
NCELL = len(RING_PARTITION) * len(EDGES)


def _table(contrast: str, accel: float, value) -> dict[str, float]:
    return {kappa_key(cell_label(c, EDGES), contrast, accel): value(c) for c in open_cells(EDGES)}


def test_unknown_name_raises_listing_the_registered_names() -> None:
    with pytest.raises(ValueError, match=r"Registered: \[.*'calibrated_gaussian'"):
        resolve_residual_scale("calibrated_gausian", kappa={}, gap_edges=EDGES)


def test_a_duplicate_registration_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_residual_scale("calibrated_gaussian")(type("Other", (), {}))


def test_reachable_from_a_cold_import_of_the_module_alone() -> None:
    """Registered is not reachable: this process already imported the module itself."""
    code = (
        "import spectramr.models.diffusion.residual_scales as r;"
        "print('calibrated_gaussian' in r.RESIDUAL_SCALES);print(r.__file__)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    found, path = out.stdout.split()
    assert found == "True"
    assert Path(path).resolve() == Path(residual_scales.__file__).resolve()


def test_scale_is_sigma_sqrt_kappa_per_cell_by_contrast_name() -> None:
    kappa = {**_table("T1", 8, lambda c: float(c)), **_table("T2", 8, lambda c: 4.0 * c)}
    provider = resolve_residual_scale("calibrated_gaussian", kappa=kappa, gap_edges=EDGES)
    assert isinstance(provider, ResidualScale)
    cells = torch.arange(-1, NCELL).repeat(2, 1).view(2, 1, -1)
    sigma = torch.tensor([0.5, 2.0], dtype=torch.float64)
    out = provider.scale(None, cells, ["T2", "T1"], 8.0, sigma)
    open_ids = set(open_cells(EDGES))
    for col, cell in enumerate(range(-1, NCELL)):
        k_t2 = 4.0 * cell if cell in open_ids else 0.0
        k_t1 = float(cell) if cell in open_ids else 0.0
        assert float(out[0, 0, col]) == pytest.approx(0.5 * k_t2**0.5)
        assert float(out[1, 0, col]) == pytest.approx(2.0 * k_t1**0.5)


def test_a_missing_open_cell_raises_and_an_explicit_zero_does_not() -> None:
    kappa = _table("T1", 8, lambda c: 0.0)
    cells = torch.zeros(1, 2, 2, dtype=torch.long)
    sigma = torch.ones(1)
    provider = resolve_residual_scale("calibrated_gaussian", kappa=kappa, gap_edges=EDGES)
    assert torch.count_nonzero(provider.scale(None, cells, ["T1"], 8.0, sigma)) == 0
    for contrast, accel in (("T2", 8.0), ("T1", 4.0)):
        with pytest.raises(ValueError, match="no calibrated kappa"):
            provider.scale(None, cells, [contrast], accel, sigma)
    kappa.pop(kappa_key("high/gap2", "T1", 8.0))
    provider = resolve_residual_scale("calibrated_gaussian", kappa=kappa, gap_edges=EDGES)
    with pytest.raises(ValueError, match="high/gap2/T1/R8"):
        provider.scale(None, cells, ["T1"], 8.0, sigma)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, "1"])
def test_an_illegal_kappa_raises(value) -> None:
    with pytest.raises(ValueError, match="kappa"):
        resolve_residual_scale(
            "calibrated_gaussian", kappa={"mid1/gap0/T1/R8": value}, gap_edges=EDGES
        )


def test_contrasts_are_names_and_must_match_the_batch() -> None:
    provider = resolve_residual_scale(
        "calibrated_gaussian", kappa=_table("T1", 8, float), gap_edges=EDGES
    )
    cells = torch.zeros(2, 2, 2, dtype=torch.long)
    for contrast in (["T1"], [0, 1]):
        with pytest.raises(ValueError, match="contrast"):
            provider.scale(None, cells, contrast, 8.0, torch.ones(2))


def test_kappa_key_spelling() -> None:
    assert kappa_key("mid1/gap0", "T1", 8) == "mid1/gap0/T1/R8"
    assert kappa_key("high/gap2", "FLAIR", 4.5) == "high/gap2/FLAIR/R4.5"
    for accel in (0.0, -2.0, float("nan"), True):
        with pytest.raises(ValueError, match="accel"):
            kappa_key("mid1/gap0", "T1", accel)
    assert set(RESIDUAL_SCALES) >= {"calibrated_gaussian"}

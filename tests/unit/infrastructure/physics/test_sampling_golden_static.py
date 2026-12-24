"""Characterisation goldens for the static ``MaskGenerator`` path (G1) and the import surface (G5).

``scripts/ci/check_mask_golden.py`` hashes accelerators only, so nothing pinned
``MaskGenerator`` before the sampling module is split. Regenerate with
``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.sampling import MaskGenerator, MaskType
from tests.fixtures.golden_compare import check_golden, golden_mismatch

from ._sampling_golden import mask_record, outcome

SHAPES = ((64, 64), (3, 48, 40))
ACCELERATIONS = (2.0, 4.0, 8.0)
SEEDS = (0, 7)
PATH = "sampling/mask_generator_static.json"


def _g1() -> dict:
    out: dict = {"masks": {}, "4d": {}, "pdf": {}, "poisson": {}, "sle": {}, "bins": {}}
    for mt in MaskType:
        for shape in SHAPES:
            for acc in ACCELERATIONS:
                for seed in SEEDS:
                    key = f"{mt.value}|{'x'.join(map(str, shape))}|R{acc:g}|s{seed}"
                    out["masks"][key] = outcome(
                        lambda mt=mt, shape=shape, acc=acc, seed=seed: mask_record(
                            MaskGenerator(seed=seed).generate_mask(mt, shape, acc)
                        )
                    )
    for per_tp in (False, True):
        key = f"cartesian_lines|per_timepoint={per_tp}"
        out["4d"][key] = outcome(
            lambda per_tp=per_tp: mask_record(
                MaskGenerator(seed=5).generate_mask_4d(
                    MaskType.CARTESIAN_LINES, (3, 2, 32, 24), 4.0, per_timepoint=per_tp
                )
            )
        )
    for n in (32, 65):
        out["pdf"][f"vd|{n}"] = torch.from_numpy(MaskGenerator.get_variable_density_pdf(n, 3.0))
    for seed in SEEDS:
        for slope in (0.0, 1.5):
            allowed = torch.ones(40, 36, dtype=torch.bool)
            allowed[18:22, 16:20] = False
            gen = torch.Generator().manual_seed(seed)
            out["poisson"][f"s{seed}|slope{slope}"] = mask_record(
                MaskGenerator.variable_density_poisson_disc(allowed, 2.5, gen, density_slope=slope)
            )
    for kappa in (2.0, 4.0):
        out["sle"][f"kappa{kappa:g}"] = outcome(
            lambda kappa=kappa: mask_record(
                MaskGenerator(seed=1)._generate_sle_kappa((48, 40), 4.0, kappa=kappa)
            )
        )
    theta = torch.linspace(-np.pi, np.pi, 17)
    traj = torch.stack([theta, torch.cos(theta) * np.pi * 0.99])
    rows, cols = MaskGenerator.trajectory_bin_indices(traj, 33, 21)
    out["bins"]["rows"], out["bins"]["cols"] = rows.tolist(), cols.tolist()
    return out


def test_mask_generator_matches_the_golden() -> None:
    check_golden(PATH, _g1())


def test_the_golden_goes_red_on_a_changed_mask_or_a_dropped_entry() -> None:
    """Rule 15: one flipped mask bit, one shifted pdf value and one dropped key are all caught."""
    record = _g1()
    key = next(k for k, v in record["masks"].items() if "sha" in v)
    flipped = {**record, "masks": {**record["masks"], key: {**record["masks"][key], "sha": "0"}}}
    assert golden_mismatch(PATH, flipped)
    pdf = dict(record["pdf"])
    pdf["vd|32"] = pdf["vd|32"] * 1.001
    assert golden_mismatch(PATH, {**record, "pdf": pdf})
    masks = dict(record["masks"])
    masks.pop(key)
    assert golden_mismatch(PATH, {**record, "masks": masks})


def test_the_golden_covers_every_mask_type() -> None:
    assert {k.split("|")[0] for k in _g1()["masks"]} == {m.value for m in MaskType}


SURFACE = [
    "ACCELERATOR_TO_MASK_TYPE",
    "ColdDiffusionAccelerator",
    "DensityNestedKSpaceAccelerator",
    "FractionalVariableDensityAccelerator",
    "KSpaceAccelerator",
    "LearnedPatternAccelerator",
    "LinearKSpaceAccelerator",
    "LowPassAccelerator",
    "MAX_ACCELERATION",
    "MaskGenerator",
    "MaskType",
    "NestedKSpaceAccelerator",
    "PartialFourierKSpaceAccelerator",
    "PoissonDiskKSpaceAccelerator",
    "RadialKSpaceAccelerator",
    "RandomCartesianKSpaceAccelerator",
    "STATIC_ONLY_MASK_TYPES",
    "SUPPORTED_ACCELERATION_TYPES",
    "SpiralKSpaceAccelerator",
    "UniformCartesianKSpaceAccelerator",
    "VDCartesian1DAccelerator",
    "VDCartesian2DGaussianAccelerator",
    "VDCartesianCAVAAccelerator",
    "VariableDensityKSpaceAccelerator",
    "create_kspace_accelerator",
    "create_mask_generator",
    "family_nests_by_construction",
    "family_reads_density_power",
    "family_reads_line_axis",
    "guaranteed_core_kind",
]


@pytest.mark.parametrize("name", SURFACE)
def test_every_public_name_imports_from_the_package(name: str) -> None:
    module = importlib.import_module("spectramr.infrastructure.physics.sampling")
    assert hasattr(module, name)


def test_the_import_surface_check_goes_red_on_a_missing_name() -> None:
    """Rule 15: a name absent from the package fails the same assertion."""
    module = importlib.import_module("spectramr.infrastructure.physics.sampling")
    assert not hasattr(module, "NotAName_" + SURFACE[0])

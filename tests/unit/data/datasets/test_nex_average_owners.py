"""Characterisation of every NEX averaging path on one repetition set (rule 17).

The same repetitions, one of them displaced by a pixel, go through each path that
averages M4Raw repetitions. The offline averages (``average_m4raw_nex.py``) must equal
the loader's registered target to float tolerance. The coil-map recipe and the pseudo-GT merge
still average as acquired, so they agree with the unregistered loader path and differ
from the registered one, which is the one that recovers the unshifted target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.m4raw.coil_map_recipe import _RECIPE_SOURCES
from spectramr.data.nex_averaging import reduce_reps as _average_reps
from spectramr.data.m4raw_registration import (
    group_shifts,
    registration_window,
)
from spectramr.data.nex_averaging import AVERAGE_MODE, average_group
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.m4raw_pseudo_gt import nex_merge
from tests.fixtures import m4raw_phantom as ph
from tests.utils import h5_fixture as h5fx
from tests.utils.nex_oracle import shift_kspace

_PHASES = (0.0, 2.1, -1.3)
_SHIFT_PX = (0.0, 1.0, 0.0)  # the second repetition moved by one pixel along x


def _reps() -> list[torch.Tensor]:
    base = torch.from_numpy(ph.kspace(ph.phantom(1.0))).to(torch.complex64)
    reps = []
    for phase, dx in zip(_PHASES, _SHIFT_PX, strict=True):
        moved = shift_kspace(base, 0.0, dx) if dx else base
        reps.append(moved * np.exp(1j * phase))
    return reps


def _truth_rss() -> torch.Tensor:
    base = torch.from_numpy(ph.kspace(ph.phantom(1.0))).to(torch.complex64)
    return ifft2c(base).abs().pow(2).sum(dim=-3).sqrt()


def _rss(kspace: torch.Tensor) -> torch.Tensor:
    return ifft2c(kspace).abs().pow(2).sum(dim=-3).sqrt()


def _write_group(tmp_path: Path, reps: list[torch.Tensor]) -> list[Path]:
    paths = []
    for i, rep in enumerate(reps, start=1):
        path = tmp_path / f"2022000001_T1{i:02d}.h5"
        with h5fx.File(path, "w") as f:
            f["kspace"] = rep.numpy()
            f["ismrmrd_header"] = ph.header()
        paths.append(path)
    return paths


def _owners(tmp_path: Path, reps: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Every path that combines one group's repetitions, applied to the same ``reps``."""
    paths = _write_group(tmp_path, reps)
    dest = tmp_path / "averaged.h5"
    average_group(paths, dest, device="cpu")
    with h5fx.File(dest) as f:
        offline = torch.from_numpy(f["kspace"][()])
    window = registration_window(reps[0].shape[0])
    shifts = group_shifts([r[window.start : window.stop] for r in reps])
    return {
        "loader_unregistered": _average_reps(reps, AVERAGE_MODE),
        "loader_registered": _average_reps(reps, AVERAGE_MODE, shifts=shifts),
        "offline_nex_averaging": offline,
        "coil_map_recipe": _RECIPE_SOURCES["all_reps_mean"](reps),
        "pseudo_gt_nex_merge": nex_merge(reps, paths)[0],
    }


@pytest.fixture
def owners(tmp_path) -> dict[str, torch.Tensor]:
    return _owners(tmp_path, _reps())


def test_the_offline_average_is_the_loaders_registered_target(owners) -> None:
    torch.testing.assert_close(
        owners["offline_nex_averaging"], owners["loader_registered"], rtol=1e-5, atol=1e-6
    )


def test_the_unregistered_paths_agree_to_float_tolerance(owners) -> None:
    reference = owners["loader_unregistered"]
    for name in ("coil_map_recipe", "pseudo_gt_nex_merge"):
        torch.testing.assert_close(owners[name], reference, rtol=1e-5, atol=1e-6, msg=name)


def test_registration_is_the_only_divergence(owners) -> None:
    assert not torch.allclose(owners["loader_registered"], owners["loader_unregistered"], atol=1e-3)


def test_registration_recovers_the_unshifted_target(owners) -> None:
    truth = _truth_rss()

    def error(kspace: torch.Tensor) -> float:
        return float((_rss(kspace) - truth).norm() / truth.norm())

    assert error(owners["loader_registered"]) < 0.5 * error(owners["loader_unregistered"])

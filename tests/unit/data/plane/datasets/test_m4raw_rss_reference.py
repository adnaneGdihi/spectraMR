"""The plane's M4Raw RSS phase reference against its owner, ``m4raw_dataset._reference_coils``:
one coil per slice, read off the input repetition alone, shared by every served tensor of the
item. The groups are built so that the per-slice, input-only rule, a whole-tensor argmax and an
all-repetition argmax pick different coils."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import ifft2c
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import _pair, assert_same_item
from tests.utils import h5_fixture as h5fx

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")

pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)

S, C, H, W = 3, 3, 8, 6
# Strongest coil per (repetition, slice): the input (rep 1) leads on 2, 0, 1; the others on 1.
LEAD = [(2, 0, 1), (1, 1, 1), (1, 1, 1)]


@pytest.fixture(autouse=True)
def _owner_shift_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "nex_cache"))


def _group(tmp_path: Path) -> list[Path]:
    paths = []
    for rep, lead in enumerate(LEAD, start=1):
        g = np.random.default_rng(rep)
        k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
            np.complex64
        )
        for s, c in enumerate(lead):
            k[s, c] *= 3 + rep  # the input's lead is weaker than any target repetition's
        paths.append(tmp_path / f"1001_T1{rep:02d}.h5")
        with h5fx.File(paths[-1], "w") as f:
            f["kspace"] = k
    return paths


def _image(subject, key: str) -> torch.Tensor:
    data = subject[key].data  # (2, H, W, S) after the combine
    return ifft2c(torch.complex(data[0], data[1]).permute(2, 0, 1))


def _read(path: Path) -> torch.Tensor:
    with h5fx.File(path, "r") as f:
        return torch.from_numpy(f["kspace"][()])


PAIR = {"target_mode": "rep_pair", "nex_target_exclude_input": True}
KW = [
    {"target_mode": "phase_aligned_mean", "emit_alternate_input": True},
    {**PAIR, "emit_target_alt": True},
    {"target_mode": "phase_aligned_mean", "slice_level_records": True},
]


@pytest.mark.parametrize("kw", KW)
def test_every_served_tensor_takes_the_owners_reference(tmp_path, kw) -> None:
    paths = _group(tmp_path)
    want, got = _pair(paths, coil_processing_mode="rss", **kw)
    first = _read(paths[0])
    coil_phase = torch.angle(ifft2c(first))  # (S, C, H, W)
    refs = owner_mod._reference_coils([first])
    for i in range(len(want)):
        w, g = want[i], got[i]
        assert_same_item(g, w, exact=False)
        sl = [int(w["slice_index"])] if kw.get("slice_level_records") else range(S)
        x = _image(g, "input")
        for j, s in enumerate(sl):
            inside = x[j].abs() > 1e-3
            gap = torch.angle(x[j] * torch.exp(-1j * coil_phase[s, refs[s]]))[inside].abs()
            assert gap.max() < 1e-3, f"slice {s}: the input is not in coil {int(refs[s])}'s frame"


def _tied_group(tmp_path: Path) -> list[Path]:
    """The input repetition ties coils 0 and 1 in energy (coil 1 is minus coil 0), coil 2 is weak;
    the other repetitions lead on coil 2, so only the input's tie rule picks the reference."""
    paths = []
    for rep in range(1, 4):
        g = np.random.default_rng(10 + rep)
        k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
            np.complex64
        )
        if rep == 1:
            k[:, 1] = -k[:, 0]
            k[:, 2] *= 0.1
        else:
            k[:, 2] *= 5
        paths.append(tmp_path / f"1001_T1{rep:02d}.h5")
        with h5fx.File(paths[-1], "w") as f:
            f["kspace"] = k
    return paths


def test_a_tie_in_coil_energy_takes_the_lowest_coil_as_the_reference(tmp_path) -> None:
    from spectramr.data.plane.datasets import m4raw as plane_mod

    paths = _tied_group(tmp_path)
    got = plane_mod.M4RawRepetitionDataset(
        paths, single_contrast=True, coil_processing_mode="rss", target_mode="phase_aligned_mean"
    )
    coil_phase = torch.angle(ifft2c(_read(paths[0])))  # (S, C, H, W)
    x = _image(got[0], "input")
    for s in range(S):
        inside = x[s].abs() > 1e-3
        gaps = [
            torch.angle(x[s] * torch.exp(-1j * coil_phase[s, c]))[inside].abs() for c in (0, 1)
        ]
        assert gaps[0].max() < 1e-3, f"slice {s}: the input is not in coil 0's frame"
        assert gaps[1].min() > 3.0, f"slice {s}: the tie went to coil 1"

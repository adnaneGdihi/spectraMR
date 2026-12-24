"""Parity of the plane ``BartKspaceDataset`` with its owner on Cartesian pairs: per item the same
keys in order, image classes, dtypes, shapes and affines in every precision mode; ``kspace``
bitwise; the recon and ``b1_map`` within a named tolerance of the owner's (the FFT); the owner's
records; a missing pair, a short payload and an unmapped dim raise as the owner's; a disabled
block is refused; the thread count changes no byte. The radial route is ``test_bart_radial.py``."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin

owner_mod = twin(__name__, "spectramr.data.datasets.bart_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.bart", exc_type=ImportError)

#: Largest |plane - owner| over max |owner| per float dtype for the recon (FFT) keys.
RECON_TOL = {torch.float32: 1e-5, torch.float64: 1e-12, torch.float16: 1e-3}
#: Largest |plane - owner| of ``b1_map`` (arccos amplifies the recon's rounding near |q| = 1).
B1_TOL = {torch.float32: 1e-3, torch.float64: 1e-9, torch.float16: 2e-3}

CASES = {
    "dam": (
        (8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2),
        {"coil": 3, "flip": 11, "readout": 0, "phase": 1},
    ),
    "odd_single_coil": ((5, 7), {"readout": 0, "phase": 1}),
    "echo": ((6, 4, 2, 1, 1, 3), {"coil": 2, "echo": 5, "readout": 0, "phase": 1}),
}


def _write(directory, name, shape, seed):
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    (directory / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(map(str, shape)) + "\n")
    arr.flatten(order="F").tofile(directory / f"{name}.cfl")


def _cfg(dim_map, **kw):
    return BartConfigSchema(enabled=True, bart_dim_map=dim_map, sampling="cartesian", **kw)


def _pair(tmp_path, case, n=2, **kw):
    shape, dim_map = CASES[case]
    for i in range(n):
        _write(tmp_path, f"{case}_{i}", shape, i)
    cfg = _cfg(dim_map, **kw)
    index = owner_mod.build_bart_index(tmp_path)
    return owner_mod.BartKspaceDataset(index, cfg), plane_mod.BartKspaceDataset(index, cfg)


def _err(g, w):
    w64, g64 = w.double(), g.double()
    return float((g64 - w64).abs().max()), float(w64.abs().max())


@pytest.fixture
def mode(request):
    configure_precision(PrecisionPlan(mode=request.param))
    yield request.param
    configure_precision(PrecisionPlan())


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"], indirect=True)
@pytest.mark.parametrize("case", list(CASES))
def test_items_match_the_owner(tmp_path, monkeypatch, mode, case):
    kw = {"b1_from_dam": True, "b1_nominal_flip_deg": 60.0} if case == "dam" else {}
    want_ds, got_ds = _pair(tmp_path, case, **kw)
    assert got_ds.index == want_ds.index and got_ds.split_records() == want_ds.split_records()
    assert len(got_ds) == len(want_ds) == len(got_ds.dry_iter())
    for i in range(len(want_ds)):
        want, got = want_ds[i], got_ds[i]
        assert list(got.keys()) == list(want.keys())
        for key, w in want.items():
            g = got[key]
            assert type(g).__name__ == type(w).__name__, key
            assert (g.data.dtype, g.data.shape) == (w.data.dtype, w.data.shape), key
            assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), key
            if key == "kspace":
                assert torch.equal(g.data, w.data)
                continue
            err, top = _err(g.data, w.data)
            if key == "b1_map":
                assert err <= B1_TOL[w.data.dtype], (key, err)
            else:
                assert err <= RECON_TOL[w.data.dtype] * top, (key, err, top)
        assert got["target"].data.data_ptr() != got["input"].data.data_ptr()


def test_a_missing_or_short_pair_and_an_unmapped_dim_raise_as_the_owner(tmp_path):
    shape, dim_map = CASES["dam"]
    canonical = {r: dim_map[r] for r in ("coil", "flip", "readout", "phase")}
    _write(tmp_path, "wide", (8, 6, 2, 3, 1, 1, 1, 1, 1, 1, 1, 2), 0)
    _write(tmp_path, "short", shape, 1)
    with open(tmp_path / "short.cfl", "r+b") as f:
        f.truncate(8 * (int(np.prod(shape)) - 1))
    cfg = _cfg(canonical)
    for name, exc in (("wide", ValueError), ("short", ValueError), ("gone", OSError)):
        index = [str(tmp_path / name)]
        with pytest.raises(exc) as want:
            owner_mod.BartKspaceDataset(index, cfg)[0]
        with pytest.raises(exc) as got:
            plane_mod.BartKspaceDataset(index, cfg)[0]
        if name == "wide":
            assert str(got.value) == str(want.value)
        if name == "short":
            assert "dim/payload mismatch" in str(got.value)


def test_a_disabled_block_is_refused_at_construction():
    with pytest.raises(ValueError, match="enabled=true"):
        plane_mod.BartKspaceDataset([], BartConfigSchema(enabled=False))


_CHILD = """
import hashlib, sys
from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.plane.datasets.bart import BartKspaceDataset
cfg = BartConfigSchema(enabled=True, bart_dim_map={"readout": 0, "phase": 1, "coil": 2, "flip": 3},
                       sampling="cartesian", b1_from_dam=True, b1_nominal_flip_deg=45.0)
ds = BartKspaceDataset([sys.argv[1]], cfg)
h = hashlib.blake2b(ds.digest.encode())
for k, v in ds[0].items():
    h.update(k.encode() + v.data.numpy().tobytes())
print(h.hexdigest())
"""


def test_the_thread_count_changes_no_byte(tmp_path):
    _write(tmp_path, "big", (96, 80, 8, 2), 3)

    def run(n):
        env = {
            **os.environ,
            "RAYON_NUM_THREADS": str(n),
            "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1",
        }
        cmd = [sys.executable, "-c", _CHILD, str(tmp_path / "big")]
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout

    assert run(1).strip().splitlines()[-1] == run(4).strip().splitlines()[-1]


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(tmp_path, "dam")[1])

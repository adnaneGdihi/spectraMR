"""Parity of the plane ``BartKspaceDataset``'s radial route with its owner. One plane item is one
``(file, slice, repetition)`` (owner ruling 2026-12-08), so the oracle is the owner on that block
written as its own pair with the two roles undeclared: per item the same keys in order, image
classes, dtypes and shapes; ``kspace`` bitwise; the recon within ``IMAGE_RTOL`` (the shared
adjoint's kernel against torchkbnufft, whose own image error is up to 7.5e-4) and ``b0_map``
within ``B0_TOL`` radians where the owner's coil-summed cross product holds signal (elsewhere its
angle is noise), on a smooth object and on white noise. Planted: the radial route's refusals, a double plan naming the adjoint, and the entry count of a
header the roles do not reach."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project.test_non_cartesian import IMAGE_RTOL

owner_mod = twin(__name__, "spectramr.data.datasets.bart_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.bart", exc_type=ImportError)

#: Largest wrapped |2 pi dTE (plane - owner)| of ``b0_map`` where the cross product exceeds
#: ``STRONG`` of its maximum, radians. White noise has no object, so a 1% cross product still
#: carries the kernels' ~5e-4 relative gap amplified up to 100x (measured worst 3.7e-2).
B0_TOL = {"smooth": 1e-3, "noise": 5e-2}
STRONG = 1e-2
DELTA_TE = 0.00246
#: The arms' layout: readout 64 (dim 1), spoke 55 (2), coil 2 (3), echo 2 (6), slice 2 (10),
#: repetition 2 (13).
SHAPE = (1, 64, 55, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2)
MAP = {"readout": 1, "spoke": 2, "coil": 3, "echo": 6, "slice": 10, "repetition": 13}


def _write(path, arr):
    path.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, arr.shape)) + "\n")
    arr.flatten(order="F").tofile(path.with_suffix(".cfl"))


def _cfg(dim_map, **kw):
    base = {
        "sampling": "radial",
        "trajectory_source": "golden_angle",
        "density_compensation": "radial",
        "b0_from_echo": True,
        "delta_te": DELTA_TE,
    }
    return BartConfigSchema(enabled=True, bart_dim_map=dim_map, **{**base, **kw})


def _arrays(seed, data="smooth"):
    """Radial k-space of a smooth object (a Gaussian along each spoke, perturbed per sample) or
    complex white noise."""
    rng = np.random.default_rng(seed)
    if data == "noise":
        return (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(np.complex64)
    r = np.arange(SHAPE[1]) - SHAPE[1] // 2
    profile = np.exp(-((r / (SHAPE[1] / 8)) ** 2)).reshape(1, -1, *([1] * (len(SHAPE) - 2)))
    phase = np.exp(1j * rng.uniform(-1, 1, SHAPE))
    return (profile * (1 + 0.1 * rng.standard_normal(SHAPE)) * phase).astype(np.complex64)


def _strong(owner, path):
    """The owner's pixels whose coil-summed inter-echo cross product holds signal."""
    arr = np.fromfile(path.with_suffix(".cfl"), dtype=np.complex64)
    dims = [int(d) for d in path.with_suffix(".hdr").read_text().split("\n")[1].split()]
    k, roles = owner_mod.canonicalize_bart_array(
        torch.from_numpy(arr.reshape(dims, order="F")), owner.cfg.bart_dim_map
    )
    e = roles.index("echo")
    i0, i1 = (owner._radial_coil_images(k.select(e, j)) for j in (0, 1))
    mag = (i1 * i0.conj()).sum(0).abs()
    return mag > STRONG * mag.max()


@pytest.mark.parametrize("data", ["smooth", "noise"])
@pytest.mark.parametrize("dcf", ["radial", "none"])
@pytest.mark.parametrize("b0", [True, False])
def test_items_match_the_owner_on_each_block(tmp_path, data, dcf, b0):
    full = _arrays(0, data)
    _write(tmp_path / "scan", full)
    kw = {"density_compensation": dcf, "b0_from_echo": b0, "delta_te": DELTA_TE if b0 else None}
    index = owner_mod.build_bart_index(tmp_path)
    got_ds = plane_mod.BartKspaceDataset(index, _cfg(MAP, **kw))
    assert len(got_ds) == len(got_ds.dry_iter()) == 2 * 2
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    owner_map = {k: v for k, v in MAP.items() if k not in ("slice", "repetition")}
    for n, (s, r) in enumerate((s, r) for s in range(2) for r in range(2)):
        path = blocks / f"b{n}"
        _write(path, full[..., s : s + 1, :, :, r : r + 1])
        owner = owner_mod.BartKspaceDataset([str(path)], _cfg(owner_map, **kw))
        want, got = owner[0], got_ds[n]
        assert list(got.keys()) == list(want.keys())
        for key, w in want.items():
            g = got[key]
            assert type(g).__name__ == type(w).__name__, key
            assert (g.data.dtype, g.data.shape) == (w.data.dtype, w.data.shape), key
            if key == "kspace":
                assert torch.equal(g.data, w.data)
            elif key == "b0_map":
                d = 2 * math.pi * DELTA_TE * (g.data.double() - w.data.double())
                wrapped = torch.atan2(torch.sin(d), torch.cos(d)).abs()[0, ..., 0]
                strong = _strong(owner, path)
                assert float(wrapped[strong].max()) <= B0_TOL[data], (n, float(wrapped.max()))
            else:
                err = float((g.data.double() - w.data.double()).abs().max())
                top = float(w.data.double().abs().max())
                assert err <= IMAGE_RTOL * top, (key, err, top)


@pytest.mark.parametrize(
    ("kw", "exc", "match"),
    [
        ({"trajectory_source": "sibling_cfl"}, NotImplementedError, "only 'golden_angle'"),
        ({"density_compensation": "iterative"}, ValueError, "skip the iterative weights"),
        ({"b1_from_dam": True, "b1_nominal_flip_deg": 60.0}, ValueError, "double-angle"),
    ],
)
def test_the_radial_refusals_raise_at_construction(kw, exc, match):
    dim_map = {**MAP, "flip": 11} if "b1_from_dam" in kw else MAP
    with pytest.raises(exc, match=match):
        plane_mod.BartKspaceDataset([], _cfg(dim_map, **kw))


def test_b0_with_a_role_the_owners_b0_cannot_permute_is_refused():
    with pytest.raises(ValueError, match=r"fails on \['frame'\]"):
        plane_mod.BartKspaceDataset([], _cfg({**MAP, "frame": 5}))
    no_coil = {k: v for k, v in MAP.items() if k != "coil"}
    with pytest.raises(ValueError, match="a missing coil"):
        plane_mod.BartKspaceDataset([], _cfg(no_coil))


def test_a_double_plan_is_refused_naming_the_adjoint():
    configure_precision(PrecisionPlan(mode="double"))
    try:
        with pytest.raises(Exception, match=r"NufftAdjointRecon.*precision 'double'"):
            plane_mod.BartKspaceDataset([], _cfg(MAP))
    finally:
        configure_precision(PrecisionPlan())


def test_a_header_short_of_a_role_gives_one_entry_and_rust_refuses_the_rank(tmp_path):
    short = _arrays(0)[..., :1, :, :, :1].reshape(SHAPE[:10])
    _write(tmp_path / "short", short)
    ds = plane_mod.BartKspaceDataset([str(tmp_path / "short")], _cfg(MAP))
    assert len(ds) == 1
    with pytest.raises(ValueError, match="exceeds BART array rank 10"):
        ds[0]

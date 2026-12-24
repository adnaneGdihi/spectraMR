"""The plane's ``load_kspace_volume``: the NEX-merged k-space allclose to the owner's (the phase
inner products are float64 sums, at ``2e-5 * max|want|``), single and double precision, complex,
re/im-pair and coil-less files, a dropped repetition with the owner's warning; given the same merge
the ``KspaceVolume`` equals the owner's; the owner's refusals in its order; the loader's thread
count changes nothing. The item read here is the headed one: the merge runs in the source's
``RepetitionAverage`` head stage, so these tests also pin that the head runs on the Python path."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from spectramr.data import kspace_volume_stack as owner_mod
from spectramr.data.index.contrast_grid import ContentKey, discover_m4raw_grid
from spectramr.data.precision import PrecisionPlan, configure_precision
from spectramr.infrastructure.physics.m4raw_pseudo_gt import nex_merge
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.test_kspace_volume_stack import _header
from tests.utils.h5py_oracle import h5py

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.kspace_volume", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

SHAPE = (4, 3, 32, 24)


def _tree(root, shapes=(SHAPE, SHAPE, SHAPE), pair=False, contrasts=("T1", "T2")):
    g = np.random.default_rng(1)
    for c in contrasts:
        for r, shape in enumerate(shapes, start=1):
            k = g.standard_normal(shape) + 1j * g.standard_normal(shape)
            k = (k * np.exp(1j * g.uniform(-3, 3))).astype(np.complex64)
            with h5py.File(root / f"2022010101_{c}{r:02d}.h5", "w") as f:
                f["kspace"] = np.stack([k.real, k.imag], -1) if pair and r == 2 else k
                h, w = shape[-2:]
                f["ismrmrd_header"] = np.bytes_(_header(matrix=(h, w)).encode())
    return discover_m4raw_grid(root, contrasts=list(contrasts), max_contrasts=len(contrasts)).keys


def _owner_merge(key):
    reps = [owner_mod._as_volume(owner_mod.load_kspace_from_h5(p), p) for p in key.paths]
    return nex_merge(reps, key.paths)


def _close(g: torch.Tensor, w: torch.Tensor) -> bool:
    return g.dtype == w.dtype and torch.allclose(g, w, rtol=0, atol=2e-5 * float(w.abs().max()))


@pytest.mark.differential
@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize(
    "shapes, pair", [((SHAPE,) * 3, False), ((SHAPE,) * 3, True), (((4, 32, 24),) * 2, False)]
)
def test_the_merge_matches_the_owner(tmp_path, precision, shapes, pair):
    configure_precision(PrecisionPlan(mode=precision))
    try:
        keys = _tree(tmp_path, shapes, pair)
        got = plane_mod.KspaceVolumeDataset(keys)
        for i, key in enumerate(keys):
            want, kept = _owner_merge(key)
            item = got[i]
            assert _close(item["kspace"].data, want) and item["n_reps"] == len(kept)
    finally:
        configure_precision(PrecisionPlan())


@pytest.mark.differential
def test_a_mismatched_repetition_is_dropped_with_the_owners_warning(tmp_path, caplog):
    keys = _tree(tmp_path, (SHAPE, (4, 2, 32, 24), SHAPE), contrasts=("T1",))
    with caplog.at_level(logging.WARNING):
        want, kept = _owner_merge(keys[0])
        owner_text = caplog.messages[-1]
        item = plane_mod.KspaceVolumeDataset(keys)[0]
    assert caplog.messages[-1] == owner_text and "dropping 1" in owner_text
    assert _close(item["kspace"].data, want) and item["n_reps"] == len(kept) == 2


@pytest.mark.differential
def test_given_the_same_merge_the_volume_is_the_owners(tmp_path, monkeypatch):
    key = _tree(tmp_path)[0]
    merged = plane_mod.KspaceVolumeDataset([key])[0]["kspace"].data
    monkeypatch.setattr(owner_mod, "nex_merge", lambda reps, paths: (merged.clone(), paths))
    want, got = owner_mod.load_kspace_volume(key), plane_mod.load_kspace_volume(key)
    for name in ("coil_images", "smaps", "magnitude"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    assert (got.p99, got.header, got.n_reps, got.key) == (want.p99, want.header, want.n_reps, key)
    assert got.provenance() == want.provenance()


def _same_error(call_owner, call_plane, err=ValueError) -> None:
    with pytest.raises(err) as w:
        call_owner()
    with pytest.raises(err) as g:
        call_plane()
    assert str(g.value) == str(w.value)


@pytest.mark.differential
def test_the_owners_refusals_in_its_order(tmp_path):
    key = _tree(tmp_path, contrasts=("T1",))[0]
    sliced = ContentKey(key.subject_id, key.contrast, 1, key.file_ids)
    empty = ContentKey(key.subject_id, key.contrast, None, ())
    (tmp_path / "thin").mkdir()
    thin = _tree(tmp_path / "thin", ((1, 3, 32, 24),) * 2, contrasts=("T1",))[0]
    for k in (sliced, empty, thin):
        _same_error(
            lambda k=k: owner_mod.load_kspace_volume(k), lambda k=k: plane_mod.load_kspace_volume(k)
        )
    # A header the owner refuses raises before any k-space read: the k-space is unreadable too.
    with h5py.File(key.paths[0], "a") as f:
        del f["ismrmrd_header"]
        f["ismrmrd_header"] = np.bytes_(_header(matrix=(24, 32)).encode())
        del f["kspace"]
        f["kspace"] = np.zeros((2, 2, 2, 32, 24), np.complex64)
    _same_error(
        lambda: owner_mod.load_kspace_volume(key), lambda: plane_mod.load_kspace_volume(key)
    )


@pytest.mark.differential
def test_a_rank_the_owner_refuses_raises_its_text(tmp_path):
    key = _tree(tmp_path, contrasts=("T1",))[0]
    with h5py.File(key.paths[1], "a") as f:
        del f["kspace"]
        f["kspace"] = np.zeros((2, 2, 4, 32, 24), np.complex64)
    _same_error(lambda: _owner_merge(key), lambda: plane_mod.KspaceVolumeDataset([key])[0])


@pytest.mark.differential
def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.KspaceVolumeDataset(_tree(tmp_path))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)

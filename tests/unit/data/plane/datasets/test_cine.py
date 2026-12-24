"""Parity of the plane ``CineMRIDataset`` with its owner: per item the same keys in order, image
classes, dtypes, shapes, bytes, affines and storage (bitwise) and the same stamps, for NIfTI
volumes of every stored kind, ``.npy`` and ``.pt`` volumes, every frame axis, sibling and self
targets, in every precision mode; the owner's refusals with the owner's texts; the options are
``cine_options``'s."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import TemporalConfigSchema
from spectramr.data.plane.datasets import _source
from spectramr.data.plane_spec.dataset_options import cine_options
from spectramr.data.precision import PrecisionPlan, active_precision, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal_nifti import _nii

owner_mod = twin(__name__, "spectramr.data.datasets.cine_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.cine", exc_type=ImportError)

SHAPE = (6, 5, 4, 3)
VOLUMES = [
    ("a.nii", np.int16, None),
    ("b.nii.gz", np.int16, (0.5, 2.0)),
    ("c.nii", np.float64, None),
    ("d.nii.gz", np.complex64, None),
    ("e.npy", np.float32, None),
    ("f.npy", np.int16, None),
    ("g.npy", np.float64, None),
    ("h.pt", torch.float32, None),
    ("i.pt", torch.float64, None),
    ("j.pt", torch.int16, None),
]


def _write(path, dtype, scale, seed, shape=SHAPE) -> str:
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape) * 40 + 60
    if path.suffix == ".npy":
        np.save(path, x.astype(dtype))
    elif path.suffix == ".pt":
        torch.save(torch.from_numpy(x).to(dtype), path)
    else:
        _nii(path, shape, dtype, scale, seed)
    return str(path)


def _index(root, sibling: bool):
    out = []
    for n, (name, dtype, scale) in enumerate(VOLUMES):
        stem, ext = name.split(".", 1)
        rec = {"path": _write(root / name, dtype, scale, n)}
        if sibling:
            rec["target_path"] = _write(root / f"{stem}_gt.{ext}", dtype, scale, 10 + n)
        if n % 3 == 0:
            rec.update(subject_id=f"s{n}", file_id=f"id{n}")
        out.append(rec)
    return out


def _config(source: str, axis: int = 3, total: int | None = None) -> TemporalConfigSchema:
    suffix = {"target_suffix": "_gt.nii.gz"} if source == "sibling" else {}
    return TemporalConfigSchema(
        enabled=True, target_source=source, frame_axis=axis, total_frames=total, **suffix
    )


def _pair(index, cfg):
    return owner_mod.CineMRIDataset(index, cfg), plane_mod.CineMRIDataset(index, cfg)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("axis", [0, 1, 2, 3])
@pytest.mark.parametrize("source", ["sibling", "self"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, axis, source):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        want, got = _pair(_index(tmp_path, source == "sibling"), _config(source, axis))
        assert len(got) == len(want) and got.split_records() == want.split_records()
        assert [list(s.keys()) for s in got.dry_iter()] == [list(s.keys()) for s in want.dry_iter()]
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            assert_same_item(got[i], w, exact=True)
    finally:
        configure_precision(PrecisionPlan())


def _raises(exc, index, cfg):
    with pytest.raises(exc) as want:
        owner_mod.CineMRIDataset(index, cfg)[0]
    with pytest.raises(exc) as got:
        plane_mod.CineMRIDataset(index, cfg)[0]
    assert str(got.value) == str(want.value)


def test_the_owners_refusals(tmp_path):
    vol = _write(tmp_path / "v.nii.gz", np.float32, None, 0)
    flat = _write(tmp_path / "flat.npy", np.float32, None, 0, (6, 5, 4))
    _raises(ValueError, [{"path": vol}], _config("self", 3, total=4))
    _raises(ValueError, [{"path": flat}], _config("self"))
    _raises(ValueError, [{"path": str(tmp_path / "v.mha")}], _config("self"))
    _raises(ValueError, [{"path": vol}], _config("sibling"))
    _raises(ValueError, [{"path": vol, "target_path": flat}], _config("sibling"))
    np.save(tmp_path / "z.npy", np.ones(SHAPE, np.complex64))
    _raises(TypeError, [{"path": str(tmp_path / "z.npy")}], _config("self"))
    off = TemporalConfigSchema(enabled=False)
    for cls in (owner_mod.CineMRIDataset, plane_mod.CineMRIDataset):
        with pytest.raises(ValueError, match=r"requires temporal_config\.enabled=True"):
            cls([], off)


def test_a_missing_volume_raises(tmp_path):
    ds = plane_mod.CineMRIDataset([{"path": str(tmp_path / "absent.nii")}], _config("self"))
    with pytest.raises(OSError):
        ds[0]


def test_the_options_are_the_derivations():
    cfg = _config("sibling", 1, total=3)
    ds = plane_mod.CineMRIDataset([], cfg)
    src = plane_mod.SOURCE
    other = _source.native.DatasetIndex(
        src.kind, [], src.options(cine_options(cfg, precision=active_precision()))
    )
    assert ds.digest == other.digest()


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(_index(tmp_path, True), _config("sibling"))[1])

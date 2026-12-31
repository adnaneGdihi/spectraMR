"""Parity of the plane ``QuantitativeMapDataset`` with its owner: per item the same keys in order,
image classes, dtypes, shapes, bytes, affines and storage (bitwise) and the same stamps, for NIfTI
(integer, scaled, float64), ``.npy``, ``.pt``, 2-D volumes and DICOM directories, both
``units``, in every precision mode; the owner's refusals with the owner's texts; the plane's own
refusals by name; the options are ``quantitative_options``'s. NIfTI files and DICOM directories
are read by ``universal_nifti``'s and ``dicom_series``' readers (``volume`` member ``maps``, M9b),
and the two declared moves from the owner are pinned against those readers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.data.encodings import read_nifti
from spectramr.data.plane.datasets import _source
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import quantitative_options
from spectramr.data.precision import (
    PrecisionPlan,
    active_precision,
    configure_precision,
    precision_options,
)
from spectramr.data.staging.plane_sources import PLANE_SOURCES
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal_nifti import _nii
from tests.utils.pydicom_oracle import require_pydicom

owner_mod = twin(__name__, "spectramr.data.datasets.quantitative_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.quantitative", exc_type=ImportError)

MODES = ["single", "double", "half", "header"]
SHAPE = (6, 5, 4)


def _write(path: Path, dtype, seed: int, shape=SHAPE, scale=None) -> str:
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape) * 40 + 60
    if path.suffix == ".npy":
        np.save(path, x.astype(dtype))
    elif path.suffix == ".pt":
        torch.save(torch.from_numpy(x).to(dtype), path)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _nii(path, shape, dtype, scale, seed)
    return str(path)


def _index(root: Path, scaled: bool) -> list[dict]:
    w = lambda name, dtype, seed, **kw: _write(root / name, dtype, seed, **kw)  # noqa: E731
    flat = (6, 5)
    return [
        {
            "input_paths": [
                w("a.nii", np.int16, 0),
                w("b.nii.gz", np.int16, 1, scale=(0.5, 2.0) if scaled else None),
                w("c.npy", np.float32, 2),
                w("d.pt", torch.float64, 3),
            ],
            "map_paths": {"t1": w("e.nii", np.float64, 4), "pd": w("f.npy", np.int16, 5)},
        },
        {
            "input_paths": [w("g.nii", np.int32, 6), w("h.pt", torch.int16, 7)],
            "map_paths": {"t1": w("i.nii.gz", np.uint8, 8), "pd": w("j.pt", torch.float32, 9)},
            "subject_id": "s1",
            "file_id": "id1",
        },
        {
            "input_paths": [w("k.npy", np.float64, 10, shape=flat)],
            "map_paths": {
                "t1": w("l.nii", np.float32, 11, shape=flat),
                "pd": w("m.npy", np.float32, 12, shape=flat),
            },
        },
    ]


_Map = Literal["t1", "t2", "t2star", "r2star", "pd", "adc", "fa_dti"]
_Source = Literal["contrasts", "maps"]


def _config(
    units: Literal["physical", "normalized"] = "physical",
    maps: tuple[_Map, ...] = ("t1", "pd"),
) -> QuantitativeConfigSchema:
    return QuantitativeConfigSchema(
        enabled=True, target_maps=list(maps), units=units, input_source="contrasts"
    )


def _pair(index, cfg):
    return owner_mod.QuantitativeMapDataset(index, cfg), plane_mod.QuantitativeMapDataset(
        index, cfg
    )


def _same(want, got, i):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = want[i]
    assert_same_item(got[i], w, exact=True)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, units):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        want, got = _pair(_index(tmp_path, scaled=mode in ("single", "header")), _config(units))
        assert len(got) == len(want) and got.split_records() == want.split_records()
        assert [list(s.keys()) for s in got.dry_iter()] == [list(s.keys()) for s in want.dry_iter()]
        for i in range(len(want)):
            if mode == "half" and units == "normalized":
                with pytest.raises(NotImplementedError, match="units='normalized'"):
                    got[i]
                continue
            _same(want, got, i)
    finally:
        configure_precision(PrecisionPlan())


def _native_image(route: str, path: str) -> torch.Tensor:
    """The ``image`` the plane's one reader of ``path``'s format serves (no stamps, no links)."""
    src = PLANE_SOURCES[route]
    core = _source.native.DatasetIndex(
        src.kind, [(path, None, "s", [], [])], src.options(precision_options(active_precision()))
    )
    return core.get(0, ScalarImage, Subject, read_nifti)["image"].data


@pytest.mark.parametrize("mode", ["double", "half"])
def test_a_scaled_nifti_is_read_as_universal_nifti_reads_it(tmp_path, mode):
    """Declared move (M9b): the owner refused a scaled NIfTI held other than float32; the plane
    reads it through ``universal_nifti``'s reader, as that route serves it."""
    configure_precision(PrecisionPlan(mode=mode))
    try:
        path = _write(tmp_path / "s.nii.gz", np.int16, 1, scale=(0.5, 2.0))
        record = {"input_paths": [path], "map_paths": {"t1": path, "pd": path}}
        got = plane_mod.QuantitativeMapDataset([record], _config())[0]
        want = _native_image("nifti", path)
        for key in ("input", "t1", "pd"):
            g = got[key].data
            assert (g.dtype, g.shape) == (want.dtype, want.shape), key
            assert g.view(torch.uint8).equal(want.view(torch.uint8)), key
    finally:
        configure_precision(PrecisionPlan())


def test_a_complex_nifti_is_refused_by_name_not_cast_to_its_real_part(tmp_path):
    """``universal_nifti``'s reader keeps a complex file's real part; a map would lose data, so the
    ``maps`` member refuses it, as an input contrast and as a map (planted, non-negotiable 3)."""
    vol = _write(tmp_path / "v.nii", np.float32, 0)
    z = _write(tmp_path / "z.nii", np.complex64, 1)
    for record in (
        {"input_paths": [z], "map_paths": {"t1": vol, "pd": vol}},
        {"input_paths": [vol], "map_paths": {"t1": vol, "pd": z}},
    ):
        with pytest.raises(NotImplementedError, match="complex NIfTI"):
            plane_mod.QuantitativeMapDataset([record], _config())[0]


@pytest.mark.differential
@pytest.mark.parametrize("mode", MODES)
def test_dicom_directories_are_read_as_dicom_series_reads_them(tmp_path, monkeypatch, mode):
    """The maps are ``dicom_series``' read, (1, x, y, z); a rescaled series under ``header`` is
    float64, as ``dicom_series`` holds it."""
    require_pydicom()
    from spectramr_io.testing.dicom import ds, write_series

    dirs = [
        write_series(tmp_path / "a", n=4, shape=(5, 6), seed=1),
        write_series(tmp_path / "b", n=4, shape=(5, 6), seed=2, RescaleSlope=ds(0.5)),
        write_series(tmp_path / "c", n=4, shape=(5, 6), seed=3, RescaleIntercept=ds(-3.25)),
    ]
    index = [{"input_paths": [str(dirs[0]), str(dirs[1])], "map_paths": {"t1": str(dirs[2])}}]
    configure_precision(PrecisionPlan(mode=mode))
    try:
        want, got = _pair(index, _config(maps=("t1",)))
        owned = want[0]
        if mode != "header":
            # The owner served (1, slice, row, column); the plane serves (1, x, y, z).
            for key in ("input", "t1"):
                assert torch.equal(got[0][key].data, owned[key].data.permute(0, 3, 2, 1)), key
        t1 = got[0]["t1"].data
        assert torch.equal(t1, _native_image("dicom", str(dirs[2])))
        if mode == "header":
            assert (t1.dtype, owned["t1"].data.dtype) == (torch.float64, torch.float32)
    finally:
        configure_precision(PrecisionPlan())


def _raises(exc, index, cfg):
    with pytest.raises(exc) as want:
        owner_mod.QuantitativeMapDataset(index, cfg)[0]
    with pytest.raises(exc) as got:
        plane_mod.QuantitativeMapDataset(index, cfg)[0]
    assert str(got.value) == str(want.value)


def test_the_owners_refusals(tmp_path):
    vol = _write(tmp_path / "v.nii.gz", np.float32, 0)
    _raises(ValueError, [{"input_paths": [], "map_paths": {"t1": vol, "pd": vol}}], _config())
    _raises(KeyError, [{"input_paths": [vol], "map_paths": {"t1": vol}}], _config())
    odd = str(tmp_path / "v.mha")
    _raises(ValueError, [{"input_paths": [odd], "map_paths": {"t1": vol, "pd": vol}}], _config())
    flat = _write(tmp_path / "flat.npy", np.float32, 1, shape=(6, 5))
    other = {"input_paths": [vol, flat], "map_paths": {"t1": vol, "pd": vol}}
    with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
        plane_mod.QuantitativeMapDataset([other], _config())[0]
    for bad, match in [
        (QuantitativeConfigSchema(enabled=False), r"requires quantitative_config\.enabled"),
        (
            QuantitativeConfigSchema.model_construct(
                enabled=True, target_maps=[], units="physical", input_source="contrasts"
            ),
            "at least one entry",
        ),
    ]:
        for cls in (owner_mod.QuantitativeMapDataset, plane_mod.QuantitativeMapDataset):
            with pytest.raises(ValueError, match=match):
                cls([], bad)
    maps = {"t1": vol, "pd": flat}
    for cls in (owner_mod.QuantitativeMapDataset, plane_mod.QuantitativeMapDataset):
        with pytest.raises(ValueError, match="disagree with the declared input_source"):
            cls([{"input_paths": [vol, flat], "map_paths": maps}], _config())


def test_a_missing_or_corrupt_volume_raises(tmp_path):
    vol = _write(tmp_path / "v.nii", np.float32, 0)
    bad = tmp_path / "bad.nii"
    bad.write_bytes(b"not a nifti")
    for path in (str(tmp_path / "absent.nii"), str(bad)):
        ds = plane_mod.QuantitativeMapDataset(
            [{"input_paths": [path], "map_paths": {"t1": vol, "pd": vol}}], _config()
        )
        with pytest.raises((OSError, ValueError)):
            ds[0]


def test_the_options_are_the_derivations():
    cfg = _config("normalized")
    ds = plane_mod.QuantitativeMapDataset([], cfg)
    src = plane_mod.SOURCE
    other = _source.native.DatasetIndex(
        src.kind, [], src.options(quantitative_options(cfg, precision=active_precision()))
    )
    assert ds.digest == other.digest()


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(_index(tmp_path, scaled=True), _config())[1])


MAPS: list[_Map] = ["pd", "t1", "t2"]


def _maps_corpus(root: Path, *, self_paired: bool, reverse_inputs: bool = False) -> list[dict]:
    """One record: map ``m`` is the constant ``1, 2, 3`` in declaration order."""
    maps = {}
    for value, m in enumerate(MAPS, start=1):
        p = root / f"subj0_{m}.npy"
        np.save(p, np.full((4, 4, 2), float(value), np.float32))
        maps[m] = str(p)
    inputs = [maps[m] for m in MAPS]
    if not self_paired:
        inputs = []
        for c in ("T1w", "T2w"):
            p = root / f"subj0_{c}.npy"
            np.save(p, np.zeros((4, 4, 2), np.float32))
            inputs.append(str(p))
    if reverse_inputs:
        inputs.reverse()
    return [{"subject_id": "Subj_00#0", "file_id": "Subj_00#0", "input_paths": inputs, "map_paths": maps}]


def _declared(source: _Source) -> QuantitativeConfigSchema:
    return QuantitativeConfigSchema(enabled=True, target_maps=MAPS, input_source=source)


def test_each_declaration_accepts_its_manifest_and_refuses_the_other(tmp_path):
    maps_index = _maps_corpus(tmp_path, self_paired=True)
    contrast_index = _maps_corpus(tmp_path, self_paired=False)
    assert len(plane_mod.QuantitativeMapDataset(maps_index, _declared("maps"))) == 1
    assert len(plane_mod.QuantitativeMapDataset(contrast_index, _declared("contrasts"))) == 1
    with pytest.raises(ValueError, match="train the identity"):
        plane_mod.QuantitativeMapDataset(maps_index, _declared("contrasts"))
    with pytest.raises(ValueError, match="input_paths are something else"):
        plane_mod.QuantitativeMapDataset(contrast_index, _declared("maps"))


def test_the_target_stacks_the_declared_maps_in_declaration_order_and_names_survive(tmp_path):
    item = plane_mod.QuantitativeMapDataset(
        _maps_corpus(tmp_path, self_paired=True), _declared("maps")
    )[0]
    target = item["target"].data
    assert target.shape[0] == len(MAPS)
    for channel in range(len(MAPS)):
        assert torch.equal(target[channel], torch.full_like(target[channel], channel + 1.0))
    assert {"t1", "t2", "pd"} <= set(item.keys())


def test_input_equals_target_only_under_the_maps_declaration(tmp_path):
    paired = plane_mod.QuantitativeMapDataset(
        _maps_corpus(tmp_path, self_paired=True), _declared("maps")
    )[0]
    assert torch.equal(paired["input"].data, paired["target"].data)
    split = plane_mod.QuantitativeMapDataset(
        _maps_corpus(tmp_path, self_paired=False), _declared("contrasts")
    )[0]
    assert not torch.equal(split["input"].data, split["target"].data[: split["input"].data.shape[0]])


def test_a_permuted_self_pairing_is_the_maps_and_keeps_the_target_order(tmp_path):
    permuted = _maps_corpus(tmp_path, self_paired=True, reverse_inputs=True)
    item = plane_mod.QuantitativeMapDataset(permuted, _declared("maps"))[0]
    for channel in range(len(MAPS)):
        assert torch.equal(item["target"].data[channel], torch.full((4, 4, 2), channel + 1.0))
    with pytest.raises(ValueError, match="train the identity"):
        plane_mod.QuantitativeMapDataset(permuted, _declared("contrasts"))

"""The dataset class seam of ``create_datasets``: under ``PLANE`` the fastMRI route builds the plane
dataset with the derived kwargs, and a route not ported to the seam is refused by name
before anything is built."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.core.seeding import SeedPlan
from tests.utils import h5_fixture as h5fx

pytest.importorskip("spectramr_io")

from spectramr.data.builders import dataset_instantiator as di
from spectramr.data.plane import datasets as plane_datasets
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.builders.test_dataset_instantiator import _m4raw_cfg
from tests.unit.data.plane_spec._settings import make_settings

S, C, H, W = 3, 2, 8, 8


def _records(tmp_path) -> list[dict]:
    """Two synthetic multi-coil fastMRI files, one record per slice (the writer pattern of
    ``test_rss_image_after_masking``)."""
    rng = np.random.default_rng(0)
    records = []
    for n in range(2):
        k = (rng.standard_normal((S, C, H, W)) + 1j * rng.standard_normal((S, C, H, W))).astype(
            np.complex64
        )
        path = tmp_path / f"file_{n}.h5"
        with h5fx.File(path, "w") as f:
            f.create_dataset("kspace", data=k)
        records += [
            {"primary_path": str(path), "file_id": f"file_{n}", "slice_index": s} for s in range(S)
        ]
    return records


def test_the_fastmri_route_builds_the_plane_universal_dataset(tmp_path):
    data = make_settings().data
    records = _records(tmp_path)
    built = di.DatasetInstantiator.create_datasets(data, records[:S], records[S:], None, None)
    for ds in built:
        assert type(ds) is plane_datasets.UniversalMRIDataset
        assert len(ds) == S
        assert ds[0]["input"].data.is_complex()


def _mixed(tmp_path) -> list[dict]:
    """One k-space file and one image-only file (``reconstruction_rss``), one record per slice."""
    image = tmp_path / "image_only.h5"
    with h5fx.File(image, "w") as f:
        f.create_dataset("reconstruction_rss", data=np.ones((S, H, W), np.float32))
    only_image = [
        {"primary_path": str(image), "file_id": "image_only", "slice_index": s} for s in range(S)
    ]
    return _records(tmp_path)[:S] + only_image


def test_the_plane_shell_takes_data_domain_file_mix(tmp_path):
    records = _mixed(tmp_path)
    refusing = make_settings().data
    assert refusing.domain.file_mix == "refuse"
    with pytest.raises(ValueError, match="mixes domains"):
        di.DatasetInstantiator.create_datasets(refusing, records, [], None, None)
    serving = make_settings(data__domain__file_mix="per_file").data
    train, _ = di.DatasetInstantiator.create_datasets(serving, records, [], None, None)
    assert len(train) == 2 * S
    assert train[0]["input"].data.is_complex() and not train[S]["input"].data.is_complex()


@pytest.mark.parametrize("dataset_type", ["nifti", "nifti_paired", "dicom"])
def test_the_plane_nifti_shell_takes_its_route_from_dataset_type(monkeypatch, dataset_type):
    seen = []

    class UniversalMRIDataset:
        def __init__(self, **kw):
            seen.append(kw)

    monkeypatch.setattr(plane_datasets, "UniversalMRIDataset", UniversalMRIDataset)
    data = make_settings(data__dataset_type=dataset_type).data
    di.DatasetInstantiator._create_nifti_universal(data, [], [], None, None)
    assert [kw["route"] for kw in seen] == [dataset_type, dataset_type]


def test_a_route_the_seam_does_not_serve_is_refused_before_anything_is_built(monkeypatch):
    def built(*_args, **_kwargs):
        raise AssertionError("a creator was looked up for a refused route")

    monkeypatch.setattr(di, "get_dataset_creator", built)
    monkeypatch.setattr(di, "stage_records", built)
    # A planted narrower seam: every real route may come to be served.
    monkeypatch.setattr(di.DatasetInstantiator, "_CLASS_SEAMED_ROUTES", frozenset({"kspace"}))
    data = make_settings(data__dataset_type="synthetic").data
    with pytest.raises(PlaneRefused) as err:
        di.DatasetInstantiator.create_datasets(data, [], [], None, None)
    assert (err.value.area, err.value.kind) == ("dataset", "synthetic")


def _vendor_tagged(monkeypatch, vendor_map, records, n_vendors=2):
    """``_create_m4raw_repetition`` over stub datasets; ``PLANE`` names the tagged class."""

    class _Built:
        def __len__(self) -> int:
            return 0

    class _Tagged(_Built):
        def __init__(self, dataset, vendors):
            self.dataset, self.vendors = dataset, vendors

    classes = {"VendorTaggedDataset": _Tagged, "M4RawRepetitionDataset": lambda _h5, **kw: _Built()}
    monkeypatch.setitem(PLANE.__dict__, "dataset", classes.__getitem__)
    monkeypatch.setattr(di.DatasetInstantiator, "_seed_plan", SeedPlan(master=0), raising=False)
    config = _m4raw_cfg(multi_contrast=SimpleNamespace(vendor_map=vendor_map, n_vendors=n_vendors))
    train = [{"primary_path": "/x/a.h5", "vendor": records[0]}]
    val = [{"primary_path": "/x/b.h5", "vendor": records[1]}]
    return di.DatasetInstantiator._create_m4raw_repetition(config, train, val, None, None), _Tagged


def test_the_vendor_tag_is_the_class_the_seam_names(monkeypatch):
    (train, val), tagged = _vendor_tagged(monkeypatch, {"siemens": 0, "ge": 1}, ["siemens", "ge"])
    assert isinstance(train, tagged) and isinstance(val, tagged)
    assert (train.vendors, val.vendors) == ({"/x/a.h5": 0}, {"/x/b.h5": 1})


def test_a_record_the_vendor_map_does_not_name_raises_before_anything_is_tagged(monkeypatch):
    with pytest.raises(ValueError, match="philips"):
        _vendor_tagged(monkeypatch, {"siemens": 0, "ge": 1}, ["siemens", "philips"])


def test_a_vendor_id_outside_n_vendors_raises_before_anything_is_tagged(monkeypatch):
    with pytest.raises(ValueError, match="outside"):
        _vendor_tagged(monkeypatch, {"siemens": 0, "ge": 2}, ["siemens", "ge"])


def test_the_m4raw_route_resolves_its_plane_class_and_an_unknown_one_is_refused():
    # M4Raw item parity waits for the M4Raw plane branch; here only the class it resolves.
    assert PLANE.dataset("M4RawRepetitionDataset") is plane_datasets.M4RawRepetitionDataset

    with pytest.raises(PlaneRefused) as err:
        PLANE.dataset("_PlantedDataset")
    assert (err.value.area, err.value.kind) == ("dataset", "_PlantedDataset")


@pytest.mark.parametrize(
    "route", ["nifti", "nifti_paired", "contrast_aware_paired", "quantitative"]
)
def test_the_nifti_routes_are_class_seamed(route):
    assert route in di.DatasetInstantiator._CLASS_SEAMED_ROUTES


@pytest.mark.parametrize(
    "name",
    [
        "ContrastAwarePairedDataset",
        "QuantitativeMapDataset",
        "SliceVolumeDataset",
        "UnpairedDomainDataset",
    ],
)
def test_each_nifti_route_class_resolves_its_plane_twin(name):
    twin = PLANE.dataset(name)
    assert twin is getattr(plane_datasets, name)
    assert twin.__module__.startswith("spectramr.data.plane.datasets.")


def _spy(monkeypatch, name):
    """Replace the plane twin ``name`` by a recorder of its constructor kwargs."""
    seen = []

    class _Spy:
        def __init__(self, *args, **kw):
            seen.append(kw)

        @classmethod
        def refuse_unbuilt(cls, **kw):
            seen.append(kw)

        def __len__(self) -> int:
            return 0

    monkeypatch.setattr(plane_datasets, name, _Spy)
    return seen


@pytest.mark.parametrize("unpaired", [False, True])
def test_the_contrast_aware_route_builds_the_plane_twins(monkeypatch, unpaired):
    paired = _spy(monkeypatch, "ContrastAwarePairedDataset")
    drawn = _spy(monkeypatch, "UnpairedDomainDataset")
    contrast = {"name": "T1w", "keywords": ["t1"]}
    data = make_settings(
        data__dataset_type="contrast_aware_paired",
        data__input_contrast=contrast,
        data__target_contrast={"name": "T2w", "keywords": ["t2"]},
        data__pairing={"unpaired_training": unpaired},
    ).data
    di.DatasetInstantiator._create_contrast_aware(data, [], [], None, None)
    assert (len(drawn), len(paired)) == ((1, 1) if unpaired else (0, 2))


def test_the_slab_wrapper_of_the_nifti_route_is_the_plane_twin(monkeypatch):
    _spy(monkeypatch, "UniversalMRIDataset")
    slabs = _spy(monkeypatch, "SliceVolumeDataset")
    data = make_settings(
        data__dataset_type="nifti_paired",
        data__sampling={"patch_size": [16, 16, 1], "enable_slice_2d": True},
    ).data
    di.DatasetInstantiator._create_nifti_universal(data, [], [], None, None)
    assert len(slabs) == 2


def test_the_quantitative_route_builds_the_plane_twin(monkeypatch, tmp_path):
    import json

    seen = _spy(monkeypatch, "QuantitativeMapDataset")
    records = [
        {"subject_id": s, "file_id": s, "input_paths": ["a"], "map_paths": {"t1": "a"}}
        for s in ("s0", "s1", "s2", "s3", "s4")
    ]
    (tmp_path / "q.json").write_text(json.dumps(records))
    data = make_settings(
        data__dataset_type="quantitative",
        data__quantitative={"enabled": True, "target_maps": ["t1"], "input_source": "maps"},
        data__source={"root": str(tmp_path), "index_path": str(tmp_path / "q.json")},
        data__split={"validation_fraction": 0.2},
    ).data
    di.DatasetInstantiator._create_quantitative_dataset(data, None, None)
    assert len(seen) == 2


def test_a_whole_pool_validation_fraction_serves_every_record_as_validation(monkeypatch, tmp_path):
    """A fit trains nothing, so its one phantom scan can be the validation item."""
    import json

    _spy(monkeypatch, "QuantitativeMapDataset")
    seen = []
    monkeypatch.setattr(
        di, "stage_records", lambda cfg, kind, train, val: seen.append((train, val)) or (train, val)
    )
    record = {"subject_id": "p", "file_id": "p", "input_paths": ["a"], "map_paths": {"t1": "a"}}
    (tmp_path / "q.json").write_text(json.dumps([record]))
    data = make_settings(
        data__dataset_type="quantitative",
        data__quantitative={"enabled": True, "target_maps": ["t1"], "input_source": "maps"},
        data__source={"root": str(tmp_path), "index_path": str(tmp_path / "q.json")},
        data__split={"validation_fraction": 1.0},
    ).data
    di.DatasetInstantiator._create_quantitative_dataset(data, None, None)
    [(train, val)] = seen
    assert train == [] and [r["subject_id"] for r in val] == ["p"]

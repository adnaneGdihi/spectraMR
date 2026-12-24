"""The cine, bids_paired, png_paired, field_ref, fmri, preprocessed and dicom routes of
``create_datasets`` built from the plane classes, on synthetic files: each route constructs the plane
class of its owner's name, through the Rust index of the kind and picking option the spec and the
shell share; the routes the owner ruled out are refused by name before anything is built; and the
seam closes over the registry (served or refused, nothing in between)."""

from __future__ import annotations

from collections.abc import Sized
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
nib = pytest.importorskip("nibabel")

from spectramr.core.seeding import SeedPlan  # noqa: E402
from spectramr.data.builders import dataset_instantiator as di  # noqa: E402
from spectramr.data.builders.dataset_routes import DATASET_REGISTRY  # noqa: E402
from spectramr.data.plane import datasets as plane_datasets  # noqa: E402
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.datasets import _source  # noqa: E402
from spectramr.data.plane_spec.build import datasets_section  # noqa: E402
from spectramr.data.plane_spec.chain_classes import PLANE  # noqa: E402
from spectramr.data.plane_spec.errors import NOT_PORTED, PlaneRefused  # noqa: E402
from tests.unit.data.plane_spec._settings import make_settings  # noqa: E402

NO_TRANSFORM = cast(Any, None)  # the plane routes never read the transforms

CLASSES = {
    "cine": "CineMRIDataset",
    "bids_paired": "BidsPairedDataset",
    "png_paired": "PngPairedDataset",
    "field_ref": "FieldRefDataset",
    "fmri": "FMRIBoldSeriesDataset",
    "preprocessed": "PreprocessedMRIDataset",
}
#: The Rust kind and picking option each route is sent as (``staging.plane_sources``).
KINDS = {
    "cine": ("volume", "frames"),
    "bids_paired": ("volume", "images"),
    "png_paired": ("png_paired", None),
    "field_ref": ("volume", "images"),
    "fmri": ("volume", "series"),
    "preprocessed": ("preprocessed", None),
    "dicom": ("dicom_series", None),
}


class _Index:
    """Records each ``DatasetIndex`` construction, then builds the real one."""

    def __init__(self) -> None:
        self.built: list[tuple[str, dict]] = []

    def __call__(self, kind, entries, options):
        self.built.append((kind, dict(options)))
        return native.DatasetIndex(kind, entries, options)

    def __getattr__(self, name):
        return getattr(native.DatasetIndex, name)


@pytest.fixture(autouse=True)
def _restore_seed_plan(monkeypatch):
    """``create_datasets`` leaves its seed plan on the class; hand it back as found."""
    monkeypatch.setattr(di.DatasetInstantiator, "_seed_plan", None, raising=False)


@pytest.fixture
def spy(monkeypatch) -> _Index:
    recorder = _Index()
    monkeypatch.setattr(_source, "native", SimpleNamespace(DatasetIndex=recorder))
    return recorder


def _nii(path, shape, seed) -> str:
    x = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    nib.save(nib.Nifti1Image(x, np.eye(4)), str(path))
    return str(path)


def _cine(root):
    for n in range(4):
        (root / f"s{n}").mkdir()  # the index's subject id is the parent directory
        _nii(root / f"s{n}" / "v.nii", (4, 3, 2, 3), n)
    return make_settings(
        data__dataset_type="cine",
        data__source={"root": str(root)},
        data__split={"validation_fraction": 0.5},
        data__temporal={
            "enabled": True,
            "glob_pattern": "*/v.nii",
            "target_source": "self",
            "frame_axis": 3,
            "total_frames": 3,
        },
    ), ([], [])


def _bids(root):
    for field, seed in (("lo", 0), ("hi", 1)):
        for sub in ("sub-01", "sub-02", "sub-03", "sub-04"):
            d = root / field / sub / "anat"
            d.mkdir(parents=True)
            _nii(d / f"{sub}_T1w.nii.gz", (4, 3, 2), seed)
    return make_settings(
        data__dataset_type="bids_paired",
        data__source={"root": str(root)},
        data__split={"validation_fraction": 0.5},
        data__bids_paired={
            "enabled": True,
            "low_field_dir": "lo",
            "high_field_dir": "hi",
            "contrasts": ["T1w"],
        },
    ), ([], [])


def _png(root):
    from tests.utils.pil_oracle import Image

    for d in ("lr", "hr"):
        (root / d).mkdir()
        for n in range(4):
            pixels = np.random.default_rng(n).integers(0, 256, (5, 6), dtype=np.uint8)
            Image.fromarray(pixels).save(root / d / f"s{n}.png")
    return make_settings(
        data__dataset_type="png_paired",
        data__source={"root": str(root)},
        data__split={"validation_fraction": 0.5},
        data__png_paired={"enabled": True, "lr_dir": "lr", "hr_dir": "hr"},
    ), ([], [])


def _field_ref(root):
    for n in range(4):
        _nii(root / f"anat_{n}.nii", (4, 3, 2), n)
    _nii(root / "b0.nii", (4, 3, 2), 9)
    return make_settings(
        data__dataset_type="field_ref",
        data__source={"root": str(root)},
        data__split={"validation_fraction": 0.5},
        data__field_ref={"enabled": True, "anatomy_glob": "anat_*", "b0_map": "b0.nii"},
    ), ([], [])


def _fmri(root):
    for n in range(4):
        _nii(root / f"s{n}_bold.nii", (4, 3, 2, 3), n)
        _nii(root / f"s{n}_bold_target.nii", (4, 3, 2, 3), 10 + n)
    return make_settings(
        data__dataset_type="fmri",
        data__source={"root": str(root)},
        data__split={"validation_fraction": 0.5},
        data__fmri={
            "enabled": True,
            "volume_glob": "*_bold.nii",
            "tr_seconds": 2.0,
            "phase_encode_axis": -1,
            "target_source": "sibling",
            "target_suffix": "_target",
        },
    ), ([], [])


def _preprocessed(root):
    from tests.unit.data.plane.datasets.test_preprocessed import _corpus

    _corpus(root)
    return make_settings(
        data__dataset_type="preprocessed",
        data__domain__output="kspace",
        data__source={"preprocessing_dir": str(root)},
    ), ([], [])


def _dicom(root):
    from spectramr_io.testing.dicom import write_series

    from tests.utils.pydicom_oracle import require_pydicom

    require_pydicom()
    records = [
        {"primary_path": str(write_series(root / name, n=3, shape=(5, 6), seed=n))}
        for n, name in enumerate(("a", "b"))
    ]
    return make_settings(data__dataset_type="dicom"), (records, records)


BUILDERS = {
    "cine": _cine,
    "bids_paired": _bids,
    "png_paired": _png,
    "field_ref": _field_ref,
    "fmri": _fmri,
    "preprocessed": _preprocessed,
    "dicom": _dicom,
}


@pytest.mark.parametrize("route", sorted(BUILDERS))
def test_the_route_builds_the_plane_class_through_its_rust_index(route, tmp_path, spy):
    settings, (train, val) = BUILDERS[route](tmp_path)
    built = di.DatasetInstantiator.create_datasets(
        settings.data,
        train,
        val,
        NO_TRANSFORM,
        NO_TRANSFORM,
        seed_plan=SeedPlan(master=0),
    )
    name = CLASSES.get(route, "UniversalMRIDataset")
    for ds in built:
        assert ds is not None
        assert type(ds) is getattr(plane_datasets, name)
        assert type(ds).__module__.startswith("spectramr.data.plane.datasets.")
        assert len(cast(Sized, ds)) > 0
    kind, layout = KINDS[route]
    assert [k for k, _ in spy.built] == [kind, kind], spy.built
    if layout is not None:
        assert [o["layout"] for _, o in spy.built] == [layout, layout]
    # The spec derives the same kind and picking option the shell sent.
    section = datasets_section(settings)[0]
    assert section["kind"] == kind and section["route"] == route
    assert section["options"].get("layout") == layout


@pytest.mark.parametrize("route", sorted(CLASSES))
def test_each_route_class_resolves_its_plane_class(route):
    name = CLASSES[route]
    assert PLANE.dataset(name) is getattr(plane_datasets, name)

@pytest.mark.parametrize("route", sorted(NOT_PORTED))
def test_a_route_the_owner_ruled_out_is_refused_by_name_before_anything_is_built(
    route, monkeypatch
):
    def built(*_args, **_kwargs):
        raise AssertionError("a creator or a split was reached for a refused route")

    monkeypatch.setattr(di, "get_dataset_creator", built)
    monkeypatch.setattr(di, "stage_records", built)
    data = make_settings(data__dataset_type="mrixfields" if route == "mrixfields" else "image").data
    with pytest.raises(PlaneRefused, match=f"does not port {route}") as err:
        di.DatasetInstantiator.create_datasets(
            data, [], [], NO_TRANSFORM, NO_TRANSFORM
        )
    assert (err.value.area, err.value.kind) == ("dataset", route)


def test_every_registered_route_is_class_seamed_or_refused_by_name():
    di.DatasetInstantiator._ensure_registered()
    seamed = di.DatasetInstantiator._CLASS_SEAMED_ROUTES
    assert not seamed & NOT_PORTED
    # kspace is the residual route of dataset_type kspace/image with an index; image_folder without.
    assert seamed | NOT_PORTED == set(DATASET_REGISTRY) | {"kspace", "image_folder"}

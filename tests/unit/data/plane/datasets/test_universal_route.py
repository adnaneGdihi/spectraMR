"""``universal_route.nifti_source``: the route (``data.dataset_type``) picks the source, a missing
or unknown one raises, and the facade's reader is resolved only on the ``dicom`` route. A file of
the other kind's format is refused once, by the Rust kind at index build, with its planned text."""

from __future__ import annotations

import pytest

from spectramr.data.plane._native import native
from spectramr.data.plane.datasets._refusal import planned
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.staging.plane_sources import PlaneSource

UNIVERSAL_VOLUME = PlaneSource("volume", (("layout", "universal"),))
DICOM_SERIES = PlaneSource("dicom_series")

route_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.universal_route", exc_type=ImportError
)


@pytest.fixture
def resolved(monkeypatch):
    """The paths the facade's reader is resolved for; ``.nii`` reads as NIfTI, ``.h5`` as
    neither, anything else as DICOM."""
    seen: list[str] = []

    class _Reader:
        def __init__(self, name):
            self.name = name

    def resolve(path):
        seen.append(path)
        if path.endswith(".h5"):
            raise ValueError(path)
        return _Reader("nifti" if path.endswith(".nii") else "dicom")

    monkeypatch.setattr(route_mod, "resolve_reader", resolve)
    return seen


def _kind(index, paired=None, route="nifti"):
    return route_mod.nifti_source(index, paired, "none", None, None, route)


@pytest.mark.parametrize(
    ("route", "paired", "kind"),
    [
        ("nifti", None, UNIVERSAL_VOLUME),
        ("nifti_paired", "nifti", UNIVERSAL_VOLUME),
        ("dicom", None, DICOM_SERIES),
    ],
)
def test_the_route_picks_the_source(resolved, route, paired, kind):
    index = [{"primary_path": "/d/a" if route == "dicom" else "/d/a.nii.gz"}]
    assert _kind(index, paired, route) == kind


def test_the_nifti_routes_resolve_no_reader_and_leave_the_format_to_the_kind(resolved):
    assert _kind([{"primary_path": f"/d/s{n}"} for n in range(50)]) == UNIVERSAL_VOLUME
    assert resolved == []


def test_the_dicom_route_resolves_each_distinct_path_once(resolved):
    _kind(
        [{"primary_path": "/d/s"}, {"primary_path": "/d/s"}, {"primary_path": "/d/t.nii"}],
        route="dicom",
    )
    assert resolved == ["/d/s", "/d/t.nii"]


def test_the_dicom_route_refuses_a_file_the_facade_cannot_read(resolved):
    with pytest.raises(NotImplementedError, match=r"a '\.h5' file under dataset_type='dicom'"):
        _kind([{"primary_path": "/d/x.h5"}], route="dicom")


@pytest.mark.parametrize(
    ("kind", "path", "what"),
    [
        (
            UNIVERSAL_VOLUME,
            "/d/s1.dcm",
            "the file '/d/s1.dcm' under dataset_type='nifti', which reads only .nii and .nii.gz "
            "(dataset_type 'dicom' reads DICOM files and series)",
        ),
        (
            DICOM_SERIES,
            "/d/a.nii.gz",
            "the NIfTI file '/d/a.nii.gz' under dataset_type='dicom' (dataset_type 'nifti' reads it)",
        ),
    ],
)
def test_a_file_of_the_other_format_is_refused_once_by_the_kind(resolved, kind, path, what):
    route = "dicom" if kind == DICOM_SERIES else "nifti"
    assert _kind([{"primary_path": path}], route=route) == kind
    entries = [(path, None, "g", [], [])]
    with pytest.raises(NotImplementedError) as e:
        native.DatasetIndex(kind.kind, entries, kind.options(precision_options(active_precision())))
    assert str(e.value) == str(planned("UniversalMRIDataset", "universal_dataset.py", what))


def test_an_unknown_route_raises_naming_the_routes():
    with pytest.raises(
        ValueError, match=r"route 'cine' is not one of \('nifti', 'nifti_paired', 'dicom'\)"
    ):
        _kind([], route="cine")


@pytest.mark.parametrize("paired", [None, "nifti"])
def test_a_missing_route_is_refused_not_inferred_from_the_strategy(paired):
    with pytest.raises(
        ValueError, match=r"route None is not one of .*pass route=data.dataset_type"
    ):
        _kind([{"primary_path": "/d/a.nii.gz"}], paired, route=None)

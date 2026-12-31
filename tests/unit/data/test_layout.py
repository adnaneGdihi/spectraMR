"""``data/layout.py``: the table covers every route and agrees with the builders that yield it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.config.schemas.data.constants import CANONICAL_DATASET_TYPES
from spectramr.config.schemas.enums import ComplexLayout
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.builders.dataset_routes import DATASET_REGISTRY
from spectramr.data.layout import ROUTE_LAYOUTS, Container, Depth, layout_for
from spectramr.data.staging.routes import route_for

pytestmark = pytest.mark.unit

RESIDUAL_ROUTES = {"kspace", "image_folder"}


def _registered() -> set[str]:
    DatasetInstantiator._ensure_registered()
    return set(DATASET_REGISTRY)


def test_every_registered_and_residual_route_declares_a_layout() -> None:
    assert set(ROUTE_LAYOUTS) == _registered() | RESIDUAL_ROUTES


@pytest.mark.parametrize("dataset_type", CANONICAL_DATASET_TYPES)
@pytest.mark.parametrize("index_path", [None, "index.json"])
def test_every_route_a_config_can_resolve_has_a_layout(dataset_type, index_path) -> None:
    data = SimpleNamespace(
        dataset_type=dataset_type,
        source=SimpleNamespace(index_path=index_path),
        manifest_roles=None,
    )
    assert route_for(data) in ROUTE_LAYOUTS


def test_dict_routes_are_served_by_the_plain_loader() -> None:
    plain = {name for name, entry in DATASET_REGISTRY.items() if entry.plain_loader}
    dicts = {r for r, layout in ROUTE_LAYOUTS.items() if layout.container is Container.DICT}
    assert dicts <= plain


def test_an_unknown_route_raises_naming_the_declared_ones() -> None:
    with pytest.raises(KeyError, match=r"no layout declared.*nifti"):
        layout_for("unknown_route")


def test_complex_layouts_are_the_two_the_data_layer_carries() -> None:
    carried = {c for layout in ROUTE_LAYOUTS.values() for c in layout.complex}
    assert carried == {ComplexLayout.NATIVE, ComplexLayout.CHANNEL_STACKED}


def test_only_dict_item_routes_name_their_axes_and_the_stamp_is_unchanged() -> None:
    named = {r for r, layout in ROUTE_LAYOUTS.items() if layout.names_its_axes}
    assert named == {"solver_items", "scanner_twin"}
    assert "names_its_axes" not in ROUTE_LAYOUTS["solver_items"].stamp()


# --- conformance: the builders yield what the table says -------------------------------------


@pytest.mark.parametrize(
    ("shape", "slice_index", "expected"),
    [
        ((4, 5, 3), None, (1, 4, 5, 3)),
        ((4, 5, 3, 2), None, (2, 4, 5, 3)),  # the trailing axis folds into channels
        ((4, 5, 3), 1, (1, 4, 5, 1)),
    ],
)
def test_nifti_files_load_as_channel_first_depth_last(
    tmp_path, shape, slice_index, expected
) -> None:
    from spectramr.data.io_strategies import NiftiStrategy
    from tests.utils import nifti_fixture as nii

    path = tmp_path / "v.nii.gz"
    nii.save(nii.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(path))
    meta = None if slice_index is None else {"slice_index": slice_index}

    assert tuple(NiftiStrategy().load(str(path), meta)["data"].shape) == expected
    assert layout_for("nifti").depth is Depth.KNOB


def test_the_route_stamp_carries_waivers_only_when_declared(monkeypatch) -> None:
    from spectramr.data import layout
    from spectramr.data.layout import dataset_route_stamp

    route = next(iter(ROUTE_LAYOUTS))
    plain = dataset_route_stamp(route, {})
    assert plain == {"name": route, "layout": ROUTE_LAYOUTS[route].stamp()}
    waived = dataset_route_stamp(route, {"rank": "why"})
    assert waived == {**plain, "expected_mismatches": {"rank": "why"}}
    monkeypatch.setattr(layout, "ROUTE_LAYOUTS", {})
    assert dataset_route_stamp(route, {})["layout"] == "undeclared"


def test_the_routes_that_serve_the_affine_of_the_file_and_guess_a_slice_axis():
    from spectramr.data.layout import ROUTE_LAYOUTS

    states = {r for r, row in ROUTE_LAYOUTS.items() if row.file_affine}
    assert states == {"nifti", "nifti_paired", "dicom", "fmri"}
    assert {r for r, row in ROUTE_LAYOUTS.items() if not row.guesses_slice_axis} == {"dicom"}

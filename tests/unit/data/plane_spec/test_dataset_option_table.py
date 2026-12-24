"""``spectramr_io``'s ``DATASET_OPTIONS`` is Rust's ``sources!`` table; every derivation of a dataset's
options emits, under the kind it is sent as, only names the table declares and every one it
requires."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from spectramr_io.dataset_option_table import DATASET_OPTIONS

from spectramr.data.plane_spec import family_options as F
from spectramr.data.plane_spec.build import datasets_section
from spectramr.data.precision import plan_for, precision_options
from spectramr.data.staging.plane_sources import PLANE_SOURCES, RAW_REPETITION_TRIPLETS
from tests.unit.data.plane_spec._settings import make_settings

PLAN = plan_for(make_settings().data)
FLOW_BLOCK = SimpleNamespace(
    grid=(8, 8, 8),
    voxel_size_mm=(1.0, 1.0, 1.0),
    frames=2,
    coils=2,
    vessels=1,
    peak_velocity=1.0,
    background_order=0,
    background_amplitude=0.1,
    noise_std=0.0,
    acceleration=2.0,
    center_fraction=0.2,
    sampling_pattern="kt_vd_gaussian",
    sampling_sigma=0.3,
)


def _declared(kind: str, options: list[tuple[str, object]]) -> None:
    names = [n for n, _, _ in DATASET_OPTIONS[kind]]
    required = {n for n, req, _ in DATASET_OPTIONS[kind] if req}
    given = [n for n, _ in options]
    assert not set(given) - set(names), (kind, sorted(set(given) - set(names)))
    assert not required - set(given), (kind, sorted(required - set(given)))
    assert len(given) == len(set(given)), (kind, given)


TRIPLETS = PLANE_SOURCES["m4raw_triplet"]
ORACLE = PLANE_SOURCES["oracle_bssfp"]
DIRECT = {
    "pde_burgers": (
        "pde_burgers",
        F.pde_options("burgers_1d", resolution=8, run_seed=0, split="train", precision=PLAN)[1],
    ),
    "pde_darcy": (
        "pde_darcy",
        F.pde_options("darcy_2d", resolution=8, run_seed=0, split="val", precision=PLAN)[1],
    ),
    "raw_repetition_triplets": (
        RAW_REPETITION_TRIPLETS.kind,
        RAW_REPETITION_TRIPLETS.options(F.m4raw_repetition_triplet_options(True, PLAN)),
    ),
    "m4raw_triplet": (TRIPLETS.kind, TRIPLETS.options(F.m4raw_triplet_options(None, PLAN))),
    "oracle_bssfp": (ORACLE.kind, ORACLE.options(precision_options(PLAN))),
    "flow_synthetic": (
        "flow_synthetic",
        F.flow_synthetic_options(FLOW_BLOCK, 1.5, "four_point_reference", "train"),
    ),
}


@pytest.mark.parametrize("name", sorted(DIRECT))
def test_a_derivation_emits_declared_options_and_every_required_one(name):
    _declared(*DIRECT[name])


SECTIONS = {
    "cine": {
        "data__dataset_type": "cine",
        "data__temporal__enabled": True,
        "data__temporal__target_source": "self",
        "data__temporal__frame_axis": 0,
        "data__temporal__total_frames": 12,
    },
    "quantitative": {
        "data__dataset_type": "quantitative",
        "data__quantitative__enabled": True,
        "data__quantitative__target_maps": ["t1", "pd"],
        "data__quantitative__units": "normalized",
        "data__quantitative__input_source": "contrasts",
    },
    "preprocessed": {"data__dataset_type": "preprocessed", "data__domain__output": "kspace"},
    "dicom": {"data__dataset_type": "dicom"},
    "nifti": {"data__dataset_type": "nifti"},
}


@pytest.mark.parametrize("route", sorted(SECTIONS))
def test_a_plan_section_sends_its_kind_and_member_with_declared_options(route):
    source = PLANE_SOURCES[route]
    for section in datasets_section(make_settings(**SECTIONS[route])):
        assert section["kind"] == source.kind
        options = list(section["options"].items())
        assert options[: len(source.pick)] == list(source.pick), route
        _declared(source.kind, options)


def test_the_unpaired_pair_emits_declared_options_and_every_required_one():
    contrasts = {"data__input_contrast": {"name": "ULF"}, "data__target_contrast": {"name": "HF"}}
    settings = make_settings(
        data__dataset_type="contrast_aware_paired",
        data__pairing__unpaired_training=True,
        **contrasts,
    )
    for section in datasets_section(settings):
        _declared(section["kind"], list(section["options"].items()))


def test_the_table_lists_every_option_once_with_a_known_type():
    kinds = {"any", "bool", "int", "ints", "number", "text", "texts"}
    for family, options in DATASET_OPTIONS.items():
        names = [n for n, _, _ in options]
        assert len(names) == len(set(names)), family
        assert {t.rstrip("?") for _, _, t in options} <= kinds, family


def test_m4raw_declares_no_split_option_since_the_strategy_splits():
    names = {n for n, _, _ in DATASET_OPTIONS["m4raw_group"]}
    assert not names & {"r2r_alpha", "r2r_split_angle_deg", "input_measured"}


def test_the_table_is_the_bindings_listing():
    native = pytest.importorskip("spectramr_io")
    served = native.plane_table()["dataset"]
    assert set(served) == set(DATASET_OPTIONS)
    for family, options in DATASET_OPTIONS.items():
        assert list(served[family]["options"]) == [n for n, _, _ in options], family

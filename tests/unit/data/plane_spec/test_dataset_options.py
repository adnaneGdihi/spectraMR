"""The spec's dataset options are the derivation the shell calls, and Rust's family accepts them."""

from __future__ import annotations

import pytest

from spectramr.data.plane_spec.build import datasets_section
from tests.unit.data.plane_spec._settings import make_settings

native = pytest.importorskip("spectramr_io")


def _accepted(section: dict) -> None:
    native.DatasetIndex(section["kind"], [], list(section["options"].items()))


def _member(side: dict) -> tuple[str, str | None]:
    """A plan item's kind and the member its leading picking option names (None: no members)."""
    first = next(iter(side["options"].items()), (None, None))
    return side["kind"], first[1] if first[0] in ("layout", "group") else None


def test_cine_derives_its_options_from_data_temporal():
    settings = make_settings(
        data__dataset_type="cine",
        data__temporal__enabled=True,
        data__temporal__target_source="self",
        data__temporal__frame_axis=0,
        data__temporal__total_frames=12,
    )
    train, validation = datasets_section(settings)
    assert _member(train) == _member(validation) == ("volume", "frames")
    for side in (train, validation):
        options = dict(side["options"])
        assert (options["frame_axis"], options["total_frames"], options["target_source"]) == (
            0,
            12,
            "self",
        )
        _accepted(side)


def test_unpaired_training_names_its_own_kind_on_the_training_side():
    contrasts = {"data__input_contrast": {"name": "ULF"}, "data__target_contrast": {"name": "HF"}}
    settings = make_settings(
        data__dataset_type="contrast_aware_paired",
        data__pairing__unpaired_training=True,
        **contrasts,
    )
    train, validation = datasets_section(settings)
    assert (_member(train), _member(validation)) == (("volume", "unpaired"), ("volume", "contrast"))
    assert dict(train["options"])["max_skip_attempts"] == 10
    assert dict(validation["options"])["skip_nan_samples"] is True
    for side in (train, validation):
        _accepted(side)
    paired = make_settings(data__dataset_type="contrast_aware_paired", **contrasts)
    assert {_member(s) for s in datasets_section(paired)} == {("volume", "contrast")}


def test_quantitative_derives_its_options_from_data_quantitative():
    settings = make_settings(
        data__dataset_type="quantitative",
        data__quantitative__enabled=True,
        data__quantitative__target_maps=["t1", "pd"],
        data__quantitative__units="normalized",
        data__quantitative__input_source="contrasts",
    )
    train, validation = datasets_section(settings)
    assert _member(train) == _member(validation) == ("volume", "maps")
    for side in (train, validation):
        options = dict(side["options"])
        assert (options["target_maps"], options["units"]) == (("t1", "pd"), "normalized")
        _accepted(side)


def test_preprocessed_derives_its_kspace_roles_from_the_task_and_artifacts():
    settings = make_settings(data__dataset_type="preprocessed", data__domain__output="kspace")
    train, validation = datasets_section(settings)
    assert train["kind"] == validation["kind"] == "preprocessed"
    for side in (train, validation):
        assert tuple(dict(side["options"])["kspace_roles"]) == ("input",)
        _accepted(side)
    swapped = make_settings(
        data__dataset_type="preprocessed",
        data__domain__output="kspace",
        data__domain__input_artifact="nifti_reconstructed",
        data__domain__target_artifact="kspace",
    )
    assert tuple(dict(datasets_section(swapped)[0]["options"])["kspace_roles"]) == ("target",)


def test_m4raw_turns_vendor_ids_on_exactly_when_the_vendor_map_is_not_empty():
    plain = make_settings(data__dataset_type="m4raw")
    tagged = make_settings(
        data__dataset_type="m4raw",
        data__multi_contrast__vendor_map={"siemens": 0, "ge": 1},
        data__multi_contrast__n_vendors=2,
    )
    for side in datasets_section(plain):
        assert "vendor_ids" not in dict(side["options"])
    for side, base in zip(datasets_section(tagged), datasets_section(plain), strict=True):
        assert dict(side["options"]).pop("vendor_ids") is True
        assert list(side["options"])[:-1] == list(base["options"])
        _accepted(side)


@pytest.mark.parametrize(
    ("dataset_type", "member"),
    [("dicom", ("dicom_series", None)), ("nifti", ("volume", "universal"))],
)
def test_the_dicom_route_is_dicom_series_and_the_nifti_route_the_universal_volume(
    dataset_type, member
):
    train, validation = datasets_section(make_settings(data__dataset_type=dataset_type))
    assert _member(train) == _member(validation) == member
    _accepted(train)


@pytest.mark.parametrize("mode", ["r2r", "nullspace_r2r"])
def test_the_shared_alternate_input_reaches_only_the_averaging_split(mode):
    """A split target's owner refuses ``emit_alternate_input``; the val split still reads it."""
    from spectramr.config.schemas.data import DataConfigSchema
    from spectramr.data.plane_spec.coil_plan import plan_without_chain
    from spectramr.data.plane_spec.m4raw_dataset_options import m4raw_split

    data = DataConfigSchema(
        dataset_type="m4raw",
        target_mode=mode,
        val_target_mode="phase_aligned_mean",
        n2n_pairing="ordered",
        pairing={"single_contrast": True},
        emit_alternate_input=True,
    )
    roots = dict.fromkeys(("coil_maps_root", "nex_shift_root", "noise_covariance_root"))
    got = {
        v: m4raw_split(
            data, validation=v, run_seed=0, coil_plan=plan_without_chain(data), roots=roots
        )["emit_alternate_input"]
        for v in (False, True)
    }
    assert got == {False: False, True: True}


def test_dataset_options_read_normalization_through_the_plan_owner():
    from spectramr.data.chain import normalization_plan
    from spectramr.data.plane_spec import m4raw_dataset_options

    assert (
        m4raw_dataset_options.dataset_normalization_options
        is normalization_plan.dataset_normalization_options
    )

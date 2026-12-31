"""A declared ``target_scanner``: read from a run config, and refused where the chain contradicts it."""

from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.declared_target_scanner import check_target_scanner
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import plane_table, validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

ENTRY: dict[str, Any] = {
    "name": "target_scanner",
    "kwargs": {"protocol": "hyperfine_rc8_axial", "tissue_contrast": "keep", "slice_mm": 5.0},
}


def _settings(**changed):
    base: dict[str, Any] = {
        "data__dataset_type": "nifti",
        "data__processing__transforms": [ENTRY],
        "data__pairing__contrasts": ["T1w"],
    }
    return make_settings(**{**base, **changed})


@pytest.mark.parametrize("role", ["train", "val"])
def test_both_chains_hold_it_with_the_contrast_the_loader_serves(role):
    chain = build_transform_chain(chain_config_from_settings(_settings()), role)
    [step] = [t for t in chain.transforms if type(t).__name__ == "TargetScanner"]
    assert step.contrast == "T1w" and step.run_seed is not None


def test_the_contrast_is_required_and_has_one_owner():
    config = chain_config_from_settings(_settings(data__pairing__contrasts=None))
    with pytest.raises(ValueError, match=r"requires `data\.pairing\.contrasts`"):
        build_transform_chain(config, "val")
    config = chain_config_from_settings(_settings(data__pairing__target_contrasts=["T2w"]))
    with pytest.raises(ValueError, match="one contrast of"):
        build_transform_chain(config, "val")
    twice = {**ENTRY, "kwargs": {**ENTRY["kwargs"], "source_contrasts": ["T1w"]}}
    config = chain_config_from_settings(_settings(data__processing__transforms=[twice]))
    with pytest.raises(ValueError, match="takes 'source_contrasts' from"):
        build_transform_chain(config, "val")


def test_data_consistency_in_the_run_config_is_seen():
    assert not chain_config_from_settings(_settings()).reads_measurement
    on = _settings(physics__data_consistency__enabled=True)
    assert chain_config_from_settings(on).reads_measurement


def test_the_plan_check_serves_it():
    if "TargetScanner" not in plane_table()["stage"]:
        pytest.skip("spectramr_io without the TargetScanner stage kind")
    validate_plane_spec(build_plane_spec(_settings()))


def _chain(**changed):
    base = {
        "acceleration": 1, "image_undersampling": False, "digital_twin_apply": False,
        "reads_measurement": False, "extra_transforms": [("target_scanner", {})],
    }  # fmt: skip
    return SimpleNamespace(**{**base, **changed})


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"acceleration": 4}, "undersampling"),
        ({"image_undersampling": True}, "undersampling"),
        ({"digital_twin_apply": True}, "digital_twin"),
        ({"reads_measurement": True}, "data consistency"),
        ({"extra_transforms": [("resize", {}), ("target_scanner", {})]}, "declared before it"),
        ({"extra_transforms": [("target_scanner", {})] * 2}, "second target_scanner"),
    ],
)
def test_a_chain_that_contradicts_it_is_refused(changed, message):
    check_target_scanner({}, _chain())
    with pytest.raises(ValueError, match=message):
        check_target_scanner({}, _chain(**changed))

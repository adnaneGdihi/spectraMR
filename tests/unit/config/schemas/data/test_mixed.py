"""``data.mixed``: what the real side of a mixed run may declare."""

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.mixed import real_data_config

REAL = {
    "dataset_type": "m4raw",
    "loader": {"batch_size": 2},
    "domain": {"target_channels": 8},
}
BLOCK = {
    "dataset_type": "scanner_twin",
    "loader": {"batch_size": 2},
    "domain": {"output": "kspace", "target_channels": 8},
    "mixed": {
        "real_share": 0.25,
        "real": REAL,
    },
}


def _mixed(block: dict) -> Any:
    """The validated ``mixed`` block of a data block."""
    return DataConfigSchema.model_validate(block).mixed


def _with(path: str, value: Any) -> dict:
    block = copy.deepcopy(BLOCK)
    *hops, leaf = path.split(".")
    at: Any = block
    for hop in hops:
        at = at.setdefault(hop, {})
    at[leaf] = value
    return block


def test_the_real_block_is_a_data_config_of_its_own():
    data = DataConfigSchema.model_validate(BLOCK)
    real = real_data_config(data)
    assert isinstance(real, DataConfigSchema)
    assert (real.dataset_type, real.loader.batch_size, real.mixed) == ("m4raw", 2, None)
    assert DataConfigSchema(dataset_type="scanner_twin").mixed is None


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("mixed.real_share", 0.0, "greater than 0"),
        ("mixed.real_share", 1.0, "less than 1"),
        ("mixed.shares", 1.0, "Extra inputs"),
        ("mixed.real.batchsize", 2, "unknown keys \\['batchsize'\\]"),
        ("mixed.real.dataset_type", "kspace", "is not one of"),
        ("mixed.real.loader.batch_size", 4, "loader.batch_size is 4"),
        ("mixed.real.domain.target_channels", 2, "domain.target_channels is 2"),
        (
            "mixed.real",
            {**REAL, "enable_test_split": True, "source": {"test_index_path": "/x.json"}},
            "does not combine with enable_test_split",
        ),
        ("domain.output", "image", "set data.domain.output: kspace"),
        ("dataset_type", "m4raw", "adds real scans to dataset_type 'scanner_twin'"),
    ],
)
def test_what_one_loop_cannot_serve_is_refused(path, value, message):
    with pytest.raises(ValidationError, match=message):
        DataConfigSchema.model_validate(_with(path, value))


_SESSIONS = {
    "manifest": "m.json",
    "contrasts": [{"contrast": "T1", "protocol": "t1w"}, {"contrast": "T2", "protocol": "t2w"}],
    "coil_maps_root": "maps",
    "coil_maps_contrast": "T1",
    "coil_maps_recipe": "input_repetition",
    "acceleration": 2.0,
    "center_fraction": 0.1,
    "line_pattern": "equispaced",
    "registration": "none",
}
_SESSION_BLOCK: dict[str, Any] = {
    "dataset_type": "scanner_twin",
    "loader": {"batch_size": 2},
    "scanner_twin": {
        "item": "session",
        "phase_encode_axis": -1,
        "patients": ["brain/healthy"],
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "t2w": {"tr_ms": 4000, "te_ms": 90}},
        "protocol_of": {"brain": ["t1w", "t2w"]},
    },
    "mixed": {"real_share": 0.5, "real_sessions": _SESSIONS},
}


def test_measured_sessions_stand_beside_item_session_with_column_lines():
    mixed = _mixed(_SESSION_BLOCK)
    assert mixed.real is None and mixed.real_sessions.test_sessions == []
    rows = copy.deepcopy(_SESSION_BLOCK)
    rows["scanner_twin"]["phase_encode_axis"] = -2
    with pytest.raises(ValidationError, match="lines are columns"):
        DataConfigSchema.model_validate(rows)
    rows["mixed"]["allow_different_line_axes"] = True
    assert _mixed(rows).real_sessions is not None


def test_validate_real_and_the_validation_manifest_go_together():
    block = copy.deepcopy(_SESSION_BLOCK)
    assert not _mixed(block).validate_real
    block["mixed"]["validate_real"] = True
    with pytest.raises(ValidationError, match="declared together"):
        DataConfigSchema.model_validate(block)
    block["mixed"]["real_sessions"] = _SESSIONS | {"validation_manifest": "val.json"}
    assert _mixed(block).validate_real
    block["mixed"]["validate_real"] = False
    with pytest.raises(ValidationError, match="declared together"):
        DataConfigSchema.model_validate(block)


def test_sessions_refuse_the_all_repetitions_maps_by_name():
    block = copy.deepcopy(_SESSION_BLOCK)
    block["mixed"]["real_sessions"] = _SESSIONS | {"coil_maps_recipe": "all_reps_mean"}
    with pytest.raises(ValidationError, match=r"all_reps_mean.*input_repetition"):
        DataConfigSchema.model_validate(block)


PAIRED = {
    "dataset_type": "scanner_twin",
    "loader": {"batch_size": 2},
    "scanner_twin": {
        "matrix": [64, 48], "fov_mm": {"brain": [128.0, 96.0]}, "patients": ["brain/healthy"],
        "protocols": {"low": {"tr_ms": 2000, "te_ms": 100}, "high": {"tr_ms": 4000, "te_ms": 80}},
        "protocol_of": {"brain": ["low"]},
        "target_scan": {"field_t": 3.0, "protocol_for": {"low": "high"}},
    },
    "mixed": {
        "real_share": 0.5,
        "real": {
            "dataset_type": "nifti_paired",
            "loader": {"batch_size": 2},
            "processing": {
                "normalization_type": "percentile",
                "normalization_kwargs": {"clamp": False},
                "transforms": [{"name": "canonical_orientation"}],
            },
            "resample": {"enabled": True, "strategy": "isotropic", "target_spacing": [2, 2, 5]},
            "crop_or_pad": {"enabled": True, "target_shape": [48, 64, 20]},
            "sampling": {"patch_size": [48, 64, 1], "enable_slice_2d": True},
        },
    },
}  # fmt: skip


def test_measured_pairs_train_beside_simulated_pairs():
    data = DataConfigSchema.model_validate(PAIRED)
    assert real_data_config(data).dataset_type == "nifti_paired"


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("scanner_twin.target_scan", None, "declare data.scanner_twin.target_scan"),
        ("domain.output", "kspace", "declare data.scanner_twin.target_scan and data.domain.output"),
        ("mixed.real.processing.transforms", [], "canonical_orientation"),
        ("mixed.real.sampling.enable_slice_2d", False, "enable_slice_2d must be true"),
        ("mixed.real.crop_or_pad.target_shape", [64, 48, 20], r"must be \[48, 64, slices\]"),
        ("mixed.real.crop_or_pad.enabled", False, "crop_or_pad.target_shape must be"),
        ("mixed.real.resample", {"enabled": False}, "resample.target_spacing must be"),
        ("mixed.real.resample.target_spacing", [2, 1, 5], "\\[2, 2, slice\\]"),
        ("mixed.real.sampling.patch_size", [32, 32, 1], "sampling.patch_size must be"),
    ],
)
def test_pairs_of_another_view_or_grid_are_refused(path, value, message):
    block = copy.deepcopy(PAIRED)
    *hops, leaf = path.split(".")
    at: Any = block
    for hop in hops:
        at = at.setdefault(hop, {})
    at[leaf] = value
    if path == "scanner_twin.target_scan":
        del block["scanner_twin"]["protocols"]["high"]
    with pytest.raises(ValidationError, match=message):
        DataConfigSchema.model_validate(block)


SIMULATED = {
    "protocol": "hyperfine_rc8_axial",
    "share": 0.5,
    "contrast_fit": {"T1w": "T1w", "FLAIR": "T2w"},
}


def _simulated(pairing=None, **options) -> dict:
    block = copy.deepcopy(PAIRED)
    block["mixed"]["simulated_input"] = {**SIMULATED, **options}
    block["mixed"]["real"]["pairing"] = {
        "contrasts": ["T1w", "FLAIR"], "bidirectional_mode": "ulf_to_hf", **(pairing or {}),
    }  # fmt: skip
    return block


def test_inputs_of_measured_pairs_can_be_simulated():
    data = DataConfigSchema.model_validate(_simulated())
    assert data.mixed.simulated_input.noise_scale == (1.0, 1.0)


@pytest.mark.parametrize(
    ("pairing", "options", "message"),
    [
        ({"bidirectional_mode": "hf_to_ulf"}, {}, "must be ulf_to_hf"),
        ({"contrasts": ["T1w"]}, {}, r"names \['FLAIR', 'T1w'\]"),
        (None, {"share": 0.0}, "greater than 0"),
        (None, {"noise_scale": [1.0, 0.5]}, "0 <= low <= high"),
        (None, {"blur": 1.0}, "Extra inputs"),
    ],
)
def test_a_simulated_input_that_cannot_be_made_is_refused(pairing, options, message):
    with pytest.raises(ValueError, match=message):
        DataConfigSchema.model_validate(_simulated(pairing, **options))


def test_only_measured_image_pairs_take_a_simulated_input():
    from spectramr.config.schemas.data.mixed import MixedDataConfigSchema
    from spectramr.config.schemas.data.simulated_input import check_simulated_input

    data = DataConfigSchema.model_validate(_simulated())
    with pytest.raises(ValueError, match="measured image pairs"):
        check_simulated_input(data, real_data_config(data), paired=False)
    with pytest.raises(ValueError, match="exactly one of real"):
        MixedDataConfigSchema(real_share=0.5, simulated_input=SIMULATED)

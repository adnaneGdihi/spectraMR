"""The subject keys are the wire names the Rust stages stamp; a rename breaks every reader."""

from __future__ import annotations

from spectramr.data import subject_keys


def test_key_values_are_the_stamped_names() -> None:
    assert subject_keys.REALISED_ACCELERATION_KEY == "realised_acceleration"
    assert subject_keys.MASK_SOURCE_KEY == "mask_source_key"
    assert subject_keys.SUPPORT_MASK_KEY == "support_mask"
    assert subject_keys.SLICE_PROFILE_RATIO_KEY == "slice_profile_ratio"
    assert subject_keys.SLICE_PROFILE_Z_AXIS_KEY == "slice_profile_z_axis"
    assert subject_keys.CALIBRATION_SOURCE_KEY == "espirit_calibration_source"
    assert subject_keys.ACS_SAMPLED_FRACTION_KEY == "espirit_acs_sampled_fraction"


def test_all_lists_every_key() -> None:
    keys = {n for n in dir(subject_keys) if n.endswith("_KEY")}
    assert keys == set(subject_keys.__all__)

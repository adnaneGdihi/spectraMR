"""``train_sampler_overrides``: what a declared train sampler block replaces."""

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.data_rules import train_sampler_overrides


def _data(**kw):
    return DataConfigSchema(**kw)


def test_a_block_replacing_explicit_sampling_values_reports_both():
    data = _data(
        sampling={"samples_per_volume": 3, "queue_length": 7},
        modes={"train": {"sampler": {"type": "uniform"}}},
    )
    assert train_sampler_overrides(data) == {
        "samples_per_volume": {"sampling": 3, "applied": 4},
        "queue_length": {"sampling": 7, "applied": 100},
    }


def test_nothing_is_reported_without_a_block_or_for_values_the_arm_left_unset():
    assert train_sampler_overrides(_data(sampling={"samples_per_volume": 3})) == {}
    assert train_sampler_overrides(_data(modes={"train": {"sampler": {"type": "uniform"}}})) == {}


@pytest.mark.parametrize(
    "dataset_type, slice_2d", [("nifti_paired", False), ("m4raw", True)]
)
def test_val_whole_volume_is_refused_where_nothing_reads_it(dataset_type, slice_2d):
    sampling = {"patch_size": [8, 8, 4], "enable_slice_2d": slice_2d, "val_whole_volume": True}
    with pytest.raises(ValueError, match="val_whole_volume needs"):
        DataConfigSchema(dataset_type=dataset_type, source={"root": "/tmp"}, sampling=sampling)


def test_val_whole_volume_is_accepted_on_the_slice_window_route():
    sampling = {"patch_size": [8, 8, 4], "enable_slice_2d": True, "val_whole_volume": True}
    data = DataConfigSchema(
        dataset_type="nifti_paired", source={"root": "/tmp"}, sampling=sampling
    )
    assert data.sampling.val_whole_volume is True

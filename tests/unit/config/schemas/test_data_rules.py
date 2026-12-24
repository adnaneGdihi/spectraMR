"""``train_sampler_overrides``: what a declared train sampler block replaces."""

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

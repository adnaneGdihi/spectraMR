"""``parse_slurm_overrides``."""

import argparse

import pytest

from spectramr.cli.commands._shared import parse_slurm_overrides


def test_pairs_and_time_merge():
    args = argparse.Namespace(slurm=["partition = gpu", "constraint=a=b"], time="1:00:00")
    assert parse_slurm_overrides(args) == {
        "partition": "gpu",
        "constraint": "a=b",
        "time": "1:00:00",
    }


@pytest.mark.parametrize(("slurm", "time"), [(["partition"], None), (["time=2:00:00"], "1:00:00")])
def test_bad_or_conflicting_input_raises(slurm, time):
    with pytest.raises(ValueError):
        parse_slurm_overrides(argparse.Namespace(slurm=slurm, time=time))

"""The echo spacing of a simulated run has one owner: the sequence it played."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.audit_plan_novel_2026_validators import (
    _validate_epi_echo_spacing_of_the_simulated_run as check,
)

SIMULATED = {
    "data": {
        "dataset_type": "scanner_twin",
        "scanner_twin": {
            "item": "series", "corrects": ["b0"], "protocols": {"bold": {"family": "echo_planar"}},
        },
    },
    "training": {"beltrami_epi_distortion": {"t_esp": "batch"}},
}  # fmt: skip


def test_the_simulated_run_and_the_measured_one_pass():
    assert check(SIMULATED) == []
    refocused = copy.deepcopy(SIMULATED)
    refocused["data"]["scanner_twin"]["protocols"]["bold"]["family"] = "spin_echo_planar"
    assert check(refocused) == []
    measured = {"data": {"dataset_type": "fmri_bold_series"}}
    assert check(measured | {"training": {"beltrami_epi_distortion": {"t_esp": 1e-3}}}) == []
    assert check(measured | {"training": {}}) == []


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("training", "beltrami_epi_distortion", "t_esp"), 5e-4, "takes no other value"),
        (("training", "beltrami_epi_distortion"), None, "takes no other value"),
        (("data", "dataset_type"), "fmri_bold_series", "batch goes with"),
        (("data", "scanner_twin", "functional"), {"slices": 4}, "one slice"),
        (("data", "scanner_twin", "functional"), {"echo_times_ms": [30, 90]}, "one echo"),
        (("data", "scanner_twin", "corrects"), ["noise"], "must name b0"),
        (("data", "scanner_twin", "protocols", "bold", "family"), "gradient_echo", "echo_planar"),
    ],
)
def test_a_second_echo_spacing_or_another_task_is_refused(path, value, message):
    config: Any = copy.deepcopy(SIMULATED)
    here = config
    for key in path[:-1]:
        here = here[key]
    here[path[-1]] = value
    found = check(config)
    assert len(found) == 1 and message in found[0]

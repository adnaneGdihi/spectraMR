"""The shared constructor checks raise the owners' messages and return the attributes both set."""

from __future__ import annotations

import pytest

from spectramr.data.stage_common.stage_options import (
    GridGroup,
    joint_rotation_options,
    operator_consistent_options,
    qmap_ulf_options,
    sim2rank_theta_range,
)


def test_joint_rotation_refuses_an_unknown_group() -> None:
    with pytest.raises(ValueError, match="Unsupported group 'SO3'"):
        joint_rotation_options("uniform", 8, "SO3", 4, None, None, ("input",))


def test_joint_rotation_normalises_types() -> None:
    got = joint_rotation_options("uniform", 8.0, "SE2", 4.0, 1, 2, ["input"])
    assert (
        got["num_samples"] == 8 and got["max_shift_px"] == 4 and got["include_keys"] == ("input",)
    )


def test_qmap_refuses_a_non_positive_field() -> None:
    args = (0.064, "pd", "t1", "t2", "input", True, "target", 0.35, 0.05, 500.0, 14.0)
    with pytest.raises(ValueError, match="b0_source must be > 0 Tesla"):
        qmap_ulf_options(0.0, *args, True, True, False, False, None)


def test_operator_consistent_needs_a_shift_bound_for_shift() -> None:
    with pytest.raises(ValueError, match="max_shift must be >= 1"):
        operator_consistent_options(
            ["shift"], None, 1.0, pe_axis="W", kspace_keys=("kspace",), source_key=None,
            max_shift=0, run_seed=None,
        )  # fmt: skip


def test_operator_consistent_groups_are_grid_groups() -> None:
    got = operator_consistent_options(
        ["flip_pe"], None, 2.0, pe_axis="W", kspace_keys=("kspace",), source_key=None,
        max_shift=4, run_seed=None,
    )  # fmt: skip
    assert got["groups"] == (GridGroup.FLIP_PE,) and got["source_key"] == "kspace"
    assert got["_noise_scale"] == pytest.approx(2.0 / got["noise_sampler"].mean_variance ** 0.5)


def test_sim2rank_theta_range_takes_a_scalar_or_a_pair() -> None:
    assert sim2rank_theta_range(0.5) == (0.5, 0.5)
    assert sim2rank_theta_range([0.2, 0.6]) == (0.2, 0.6)
    with pytest.raises(ValueError, match="theta must be"):
        sim2rank_theta_range([0.5])

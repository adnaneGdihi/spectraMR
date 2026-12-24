"""Characterization of the M4Raw repetition rules and the option tables they own."""

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.repetition_rules import (
    AVERAGING_TARGET_MODES,
    N2N_PAIRINGS,
    emit_alternate_input_needs_a_second_repetition,
    n2n_pairing_matches_its_target,
)
from spectramr.config.schemas.data.root_fields_target import VALID_TARGET_MODES


def _data(**kw):
    base = {
        "dataset_type": "m4raw",
        "use_repetitions": True,
        "pairing": SimpleNamespace(single_contrast=True),
        "nex_target_exclude_input": True,
        "n2n_pairing": None,
        "target_mode": "complex_mean",
        "val_target_mode": None,
        "emit_alternate_input": False,
    }
    return SimpleNamespace(**{**base, **kw})


def test_the_pairing_table_names_the_target_mode_each_pairing_draws_from():
    assert {
        "random_pair": {"rep_pair"},
        "one_vs_rest_mean": {"phase_aligned_mean"},
        "ordered": {"r2r", "nullspace_r2r"},
        "kernel_source": {"rep_pair"},
        "direction_pair": {"rep_pair"},
    } == N2N_PAIRINGS
    assert {"complex_mean", "phase_aligned_mean"} == AVERAGING_TARGET_MODES
    assert set().union(*N2N_PAIRINGS.values()) <= VALID_TARGET_MODES


@pytest.mark.parametrize(
    ("pairing", "mode"), [(p, m) for p, modes in N2N_PAIRINGS.items() for m in sorted(modes)]
)
def test_a_pairing_accepts_each_target_mode_it_names(pairing, mode):
    assert n2n_pairing_matches_its_target(_data(n2n_pairing=pairing, target_mode=mode)) is None


def test_a_pairing_refuses_a_target_mode_it_does_not_name():
    with pytest.raises(ValueError, match="draws from"):
        n2n_pairing_matches_its_target(_data(n2n_pairing="ordered", target_mode="rep_pair"))


@pytest.mark.parametrize("mode", ["r2r", "nullspace_r2r"])
@pytest.mark.parametrize("pairing", [None, "random_pair", "one_vs_rest_mean"])
def test_a_split_target_without_the_ordered_pairing_is_refused(mode, pairing):
    """PLANTED: nothing else splits the served measurement, so the arm would train the identity."""
    with pytest.raises(ValueError, match="split by NoiseToNoiseStrategy"):
        n2n_pairing_matches_its_target(_data(n2n_pairing=pairing, target_mode=mode))


def test_an_averaging_target_may_emit_the_alternate_input():
    data = _data(emit_alternate_input=True, target_mode="phase_aligned_mean")
    assert emit_alternate_input_needs_a_second_repetition(data) is None


def test_a_split_target_may_not_emit_the_alternate_input():
    data = _data(emit_alternate_input=True, target_mode="r2r")
    with pytest.raises(ValueError, match="neither split averages"):
        emit_alternate_input_needs_a_second_repetition(data)

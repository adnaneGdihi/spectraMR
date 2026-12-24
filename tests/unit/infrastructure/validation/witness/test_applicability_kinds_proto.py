"""SPEC-LIFECYCLE-001 X4: ``Applicability.kinds`` keeps a training witness off an operation YAML."""

import pytest

from spectramr.infrastructure.validation.witness.registry import Applicability

pytestmark = pytest.mark.unit

X4 = "SPEC-LIFECYCLE-001 X4"
OPERATION = {"operation": "ema_select", "sources": ["a/checkpoints/best.pt"]}
TRAINING = {"training": {"training_mode": "ssdu"}, "model": {"model_type": "unet"}}


def test_an_unrestricted_witness_matches_a_training_config_and_an_empty_one():
    assert Applicability().matches(TRAINING)
    assert Applicability().matches({})


def test_a_training_restricted_witness_no_longer_matches_an_operation_yaml():
    # Rewritten on purpose (W0.6): before kinds, only absent keys kept an operation YAML out.
    assert not Applicability(model_types=frozenset({"unet"})).matches(
        {**OPERATION, "model": {"model_type": "unet"}}
    )


def test_today_the_paths_do_not_read_an_operation_key():
    assert [attr for attr, _ in Applicability._PATHS] == [
        "model_types",
        "training_modes",
        "regimes",
    ]


def test_kinds_defaults_to_train():
    assert Applicability().kinds == frozenset({"train"})


def test_a_default_witness_no_longer_matches_an_operation_yaml():
    assert not Applicability().matches(OPERATION)


def test_an_operation_witness_opts_in():
    assert Applicability(kinds=frozenset({"operation"})).matches(OPERATION)


def test_an_operation_witness_does_not_match_a_training_yaml():
    assert not Applicability(kinds=frozenset({"operation"})).matches(TRAINING)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind"):
        Applicability(kinds=frozenset({"evaluate"}))

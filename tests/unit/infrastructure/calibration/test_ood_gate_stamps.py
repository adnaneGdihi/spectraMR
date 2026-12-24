"""SPEC-LIFECYCLE-001 U2: the predict-time refusals of a gated checkpoint."""

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate_stamps import require_gate, verify_gate_stamps

_SECTION = {
    "alpha": 0.1, "n": 99, "score": "ndcr", "tie_rule": "ge", "table_sha256": "t",
    "weights_sha256": "w1", "input_sampling": "retrospective", "transform_signature": "s1",
}  # fmt: skip


def test_matching_stamps_pass():
    verify_gate_stamps(
        _SECTION, weights_sha256="w1", input_sampling="retrospective", transform_signature="s1"
    )


def test_a_missing_stamp_refuses():
    with pytest.raises(ConfigurationError, match="weights_sha256"):
        verify_gate_stamps(
            {k: v for k, v in _SECTION.items() if k != "weights_sha256"},
            weights_sha256="w1", input_sampling="retrospective", transform_signature="s1",
        )  # fmt: skip


def test_changed_weights_hash_refuses():
    with pytest.raises(ConfigurationError, match="weights_sha256"):
        verify_gate_stamps(
            _SECTION, weights_sha256="w2", input_sampling="retrospective", transform_signature="s1"
        )


def test_input_sampling_mismatch_refuses_and_names_both_values():
    with pytest.raises(ConfigurationError, match="refit the gate on this route"):
        verify_gate_stamps(
            {**_SECTION, "input_sampling": "retrospective"},
            weights_sha256="w1", input_sampling="acquired", transform_signature="s1",
        )  # fmt: skip


def test_transform_signature_mismatch_refuses():
    with pytest.raises(ConfigurationError, match="transform_signature"):
        verify_gate_stamps(
            _SECTION, weights_sha256="w1", input_sampling="retrospective", transform_signature="s2"
        )


def test_acquired_input_on_a_gated_checkpoint_raises_ruling_6d4():
    gated = {**_SECTION, "input_sampling": "acquired"}
    with pytest.raises(ConfigurationError, match="acquired"):
        verify_gate_stamps(
            gated, weights_sha256="w1", input_sampling="acquired", transform_signature="s1"
        )


def test_require_gate_without_a_gate_refuses_and_names_the_fit_command():
    with pytest.raises(ConfigurationError, match="checkpoint-op run"):
        require_gate(None, "/ckpt/final.pt", True)


def test_no_gate_and_not_required_is_allowed():
    require_gate(None, "/ckpt/final.pt", False)

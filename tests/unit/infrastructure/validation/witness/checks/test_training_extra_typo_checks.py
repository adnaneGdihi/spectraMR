"""Planted violations for ``training_extras_near_declared``."""

from __future__ import annotations

import subprocess
import sys

import pytest

from spectramr.infrastructure.validation.witness.checks import training_extra_typo_checks as tet
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _verdict(training: dict):
    return tet.training_extras_near_declared(
        WitnessSubject.for_ci("arm.yaml", {"training": training})
    )


@pytest.mark.parametrize(
    ("typo", "meant"),
    [
        ("determinstic", "deterministic"),  # deletion
        ("enable_cudn", "enable_cudnn"),  # deletion at the end
        ("deterministik", "deterministic"),  # substitution
        ("enabel_cudnn", "enable_cudnn"),  # transposition = two edits
    ],
)
def test_a_misspelt_key_fires_as_a_warning_naming_it(typo: str, meant: str) -> None:
    verdict = _verdict({typo: False})
    assert verdict.passed is False
    assert verdict.severity is Severity.WARNING
    assert f"training.{typo}" in verdict.message and f"training.{meant}" in verdict.message
    assert verdict.yaml_keys == (f"training.{typo}",)


def test_every_misspelt_key_is_named() -> None:
    found = tet.misspelt_training_extras(
        {"training": {"determinstic": False, "enable_cudn": False}}
    )
    assert set(found) == {"determinstic", "enable_cudn"}


@pytest.mark.parametrize("key", ["deterministic", "enable_cudnn", "validate_only"])
def test_a_correctly_spelt_declared_key_passes(key: str) -> None:
    assert _verdict({key: False}).passed is True


def test_a_legitimate_extra_far_from_every_declared_name_passes() -> None:
    assert _verdict({"phase_safe_attention_num_heads": 4, "lambda_holography": 0.1}).passed


def test_no_training_block_passes() -> None:
    assert tet.training_extras_near_declared(WitnessSubject.for_ci("a.yaml", {})).passed


def test_the_distance_is_capped_at_two() -> None:
    assert tet.edit_distance("deterministic", "determinstic") == 1
    assert tet.edit_distance("abcdef", "uvwxyz") == tet.MAX_DISTANCE + 1


def test_a_length_gap_beyond_two_is_never_a_near_miss() -> None:
    assert tet.edit_distance("multi", "multi_abc") == tet.MAX_DISTANCE + 1


def test_keys_below_the_length_floor_are_not_compared() -> None:
    """PLANTED both sides: ``ssdx`` is one edit from ``ssdu`` but short; ``latnt`` is not."""
    assert {"ssdu", "latent"} <= tet.declared_training_keys()
    assert tet.MIN_KEY_LENGTH == 5
    assert _verdict({"ssdx": 1, "ssl": 1, "tta": 1}).passed is True
    verdict = _verdict({"latnt": 1})
    assert verdict.passed is False and "training.latent" in verdict.message


_ARM = """\
config_version: '1.0'
workflow: {regime: mri_structural, task: reconstruction}
checkpoint: {}
logging: {sinks: {level: warning}, intervals: {log: 10}}
model: {model_type: variational_network, in_channels: 1, out_channels: 1}
optimization: {optimizer: {learning_rate: 0.0001}}
data: {loader: {batch_size: 2}}
run: {device: cpu, seed: 42}
training: {training_mode: reconstruction%s}
"""


@pytest.mark.parametrize(("extra", "fires"), [(", enable_cudn: false", True), ("", False)])
def test_it_fires_through_the_audits_witness_run(tmp_path, extra: str, fires: bool) -> None:
    """The ``spectramr audit`` subject: resolved settings, dumped, run at Tier 0/1."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.witness import Tier, WitnessSubject, run_witnesses

    path = tmp_path / "arm.yaml"
    path.write_text(_ARM % extra)
    subject = WitnessSubject.for_audit(str(path), TrainingSettings.from_yaml(path))
    tiers = frozenset({Tier.T0, Tier.T1})
    verdicts = {v.witness_name: v for v in run_witnesses(subject, tiers=tiers)}
    verdict = verdicts[tet._NAME]
    assert verdict.passed is not fires
    if fires:
        assert "training.enable_cudn" in verdict.message
        assert "training.enable_cudnn" in verdict.message


def test_it_is_registered_and_reachable_from_a_cold_import() -> None:
    """Registered in this process is not reachable: a cold import of the package alone."""
    code = (
        "from spectramr.infrastructure.validation.witness import get_witness_registry as g;"
        "x = g().get('training_extras_near_declared');"
        "print(x is not None and sorted(t.name for t in x.tiers))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "['T0', 'T1']"

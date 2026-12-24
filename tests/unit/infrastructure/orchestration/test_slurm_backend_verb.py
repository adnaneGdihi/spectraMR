"""SPEC-LIFECYCLE-001 X3: ``generate_job_script`` hardcodes the train verb; an operation needs its own.

The train script is unchanged; an operation job emits ``checkpoint-op run``, no auto-``predict`` epilogue, no torchrun.
"""

import inspect

import pytest

from spectramr.infrastructure.orchestration.slurm_backend import SLURMBackend

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _account(monkeypatch):
    monkeypatch.setenv("SPECTRAMR_SLURM_ACCOUNT", "test_alloc")
    monkeypatch.delenv("SPECTRAMR_SLURM_PARTITION", raising=False)
    monkeypatch.delenv("SPECTRAMR_SLURM_MAIL_USER", raising=False)


def _script(**extra):
    return SLURMBackend.generate_job_script(
        experiment_name="exp",
        config_path="arm.yaml",
        output_dir="/out",
        base_dir="/repo",
        test_manifest="/m.txt",
        **extra,
    )


def test_today_a_job_always_trains():
    script = _script()
    assert "python -m spectramr.cli train --config" in script
    assert "-m spectramr.cli train-distributed --config" in script
    assert "checkpoint-op" not in script


def test_today_every_job_ends_with_the_auto_predict_epilogue():
    script = _script()
    assert "python -m spectramr.cli predict" in script
    assert "Automated Inference" in script


def test_today_the_checkpoint_injection_targets_a_config_override():
    script = _script(checkpoint_injections={"model.checkpoint_path": "/parent"})
    assert "PARENT_CHECKPOINT_0" in script
    assert "-O model.checkpoint_path=" in script


def test_generate_job_script_takes_a_verb():
    parameters = inspect.signature(SLURMBackend.generate_job_script).parameters
    assert parameters["verb"].default == "train"


def test_an_operation_job_emits_checkpoint_op_run():
    script = _script(verb="checkpoint-op run")
    assert "checkpoint-op run" in script
    assert "-m spectramr.cli train" not in script


def test_an_operation_job_has_no_auto_predict_epilogue():
    script = _script(verb="checkpoint-op run")
    assert "spectramr.cli predict" not in script
    assert "Automated Inference" not in script


def test_an_operation_job_never_goes_through_torchrun():
    script = _script(verb="checkpoint-op run", slurm_params={"gpus": 2})
    assert "torchrun" not in script
    assert "train-distributed" not in script


def test_an_unknown_verb_is_refused():
    with pytest.raises(ValueError, match="verb"):
        _script(verb="serve")

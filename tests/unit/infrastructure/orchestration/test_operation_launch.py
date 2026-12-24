"""SPEC-LIFECYCLE-001 X3: the job script of a ``kind: operation`` arm."""

import pytest

from spectramr.infrastructure.orchestration.operation_launch import OPERATION_VERB
from spectramr.infrastructure.orchestration.slurm_backend import SLURMBackend

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _account(monkeypatch):
    monkeypatch.setenv("SPECTRAMR_SLURM_ACCOUNT", "test_alloc")


def _script(config="/a b/op.yaml", verb=OPERATION_VERB):
    return SLURMBackend.generate_job_script(
        experiment_name="op", config_path=config, output_dir="/out", base_dir="/repo", verb=verb
    )


def test_the_script_runs_the_verb_on_the_quoted_config_and_keeps_the_exit_handling():
    script = _script()
    assert "checkpoint-op run" in script and "op.yaml" in script
    assert "eval ${TRAIN_CMD}" in script and "exit ${TRAIN_EXIT_CODE}" in script


def test_an_unknown_verb_raises():
    with pytest.raises(ValueError, match="unknown job verb"):
        _script(verb="predict")


def test_the_operation_script_has_no_train_launch_or_epilogue_and_the_train_script_has_both():
    op, train = _script(), _script(verb="train")
    assert not any(w in op for w in ("torchrun", "train-distributed", "predict", "Training completed"))
    assert all(w in train for w in ("torchrun", "train-distributed", "predict", "Training completed"))


def test_an_operation_script_resolves_its_injected_checkpoint_and_writes_into_its_own_run_dir():
    script = SLURMBackend.generate_job_script(
        experiment_name="op", config_path="/a/op.yaml", output_dir="/out/op", base_dir="/repo",
        verb=OPERATION_VERB, checkpoint_injections={"x": "/out/parent"},
    )  # fmt: skip
    assert "resolve_checkpoint /out/parent/checkpoints" in script
    assert '--source \\"${PARENT_CHECKPOINT_0}\\"' in script and "--run-dir /out/op" in script

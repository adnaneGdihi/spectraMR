"""``cpus_per_task: auto`` requests what an earlier run measured, and says when none did."""

import argparse
import json
import logging

import pytest

from spectramr.config.schemas.campaign import SlurmDefaultsSchema
from spectramr.infrastructure.execution.cpu_request import resolve_cpus_per_task
from spectramr.infrastructure.orchestration.slurm_backend import SLURMBackend


def _run(path, cpus):
    path.mkdir(parents=True)
    record = {"cpu_profile": {"demand": {"recommended_cpus": cpus}}}
    (path / "run_summary.json").write_text(json.dumps(record))
    return path


def test_auto_takes_the_largest_measured_need_per_gpu(tmp_path):
    runs = [_run(tmp_path / "a", 2), _run(tmp_path / "b", 3), tmp_path / "never_ran"]
    assert resolve_cpus_per_task("auto", lambda: runs, gpus=1) == 3
    assert resolve_cpus_per_task("auto", lambda: runs, gpus=4) == 12
    assert resolve_cpus_per_task("auto", lambda: runs, gpus=8, nodes=2) == 12


def test_auto_without_a_measurement_warns_and_uses_the_default(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert resolve_cpus_per_task("auto", lambda: [tmp_path], gpus=1) == 8
    assert "no earlier run" in caplog.text


def test_a_number_is_used_as_given(tmp_path):
    assert resolve_cpus_per_task("6", lambda: [_run(tmp_path / "a", 2)], gpus=4) == 6


@pytest.mark.parametrize("bad", ["0", "-1", "many", 0])
def test_anything_else_raises(bad):
    with pytest.raises(ValueError, match="cpus_per_task"):
        resolve_cpus_per_task(bad, list, gpus=1)


def test_the_campaign_schema_takes_auto_and_still_coerces_numbers():
    assert SlurmDefaultsSchema(cpus_per_task="auto").cpus_per_task == "auto"
    assert SlurmDefaultsSchema(cpus_per_task="4").cpus_per_task == 4
    with pytest.raises(ValueError):
        SlurmDefaultsSchema(cpus_per_task=0)


@pytest.mark.parametrize(("extra", "cores"), [({}, 3), ({"inference_checkpoints": "c.txt"}, 8)])
def test_a_training_array_requests_the_measured_cores(tmp_path, monkeypatch, extra, cores):
    """An inference array over the same arms does different work, so it takes the default."""
    monkeypatch.setenv("SPECTRAMR_SLURM_ACCOUNT", "acct")
    _run(tmp_path / "out" / "arm_a", 3)
    script = SLURMBackend(dry_run=True).generate_array_job_script(
        manifest_path="m.txt",
        manifest_text="configs/arm_a.yaml\nconfigs/arm_b.yaml\n",
        n_tasks=2,
        concurrency=2,
        output_base=str(tmp_path / "out"),
        base_dir=str(tmp_path),
        slurm_params={"cpus_per_task": "auto"},
        **extra,
    )
    assert f"#SBATCH --cpus-per-task={cores}\n" in script


def test_launch_auto_reads_the_arms_own_run(tmp_path, monkeypatch):
    from spectramr.cli import launch

    monkeypatch.setattr(launch, "_run_dir_of", lambda config: _run(tmp_path / "run", 2))
    args = argparse.Namespace(config=tmp_path / "arm.yaml", cpus_per_task="auto", gpus=2)
    assert launch._resources_from_args(args).cpus_per_task == 4

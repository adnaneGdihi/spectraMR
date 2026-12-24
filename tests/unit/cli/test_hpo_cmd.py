"""``spectramr hpo``: --check, refusals exit 2 with a message, and a cold-subprocess run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

import spectramr

TEMPLATE = Path(__file__).parents[3] / "experiments/templates/comprehensive_config_template.yaml"
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}


def _study(tmp_path: Path, parameters) -> Path:
    path = tmp_path / "s.hpo.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "base": str(TEMPLATE),
                "objective": {"metric": "val_psnr", "direction": "maximize"},
                "max_iterations_per_trial": 10,
                "parameters": parameters,
            }
        )
    )
    return path


def _run(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "spectramr.cli", "hpo", *argv],
        capture_output=True,
        text=True,
        env={
            "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1",
            "PATH": "/usr/bin",
            "HOME": "/tmp",
            "PYTHONPATH": str(Path(spectramr.__file__).parents[1]),
        },
    )


def test_check_prints_the_space_and_exits_zero(tmp_path):
    r = _run(str(_study(tmp_path, {"optimization.optimizer.learning_rate": LR})), "--check")
    assert r.returncode == 0, r.stderr[-500:]
    assert "optimization.optimizer.learning_rate: loguniform [1e-05, 0.001]" in r.stdout
    assert "defaulted" in r.stdout


def test_an_unread_path_exits_two_and_says_what_to_change(tmp_path):
    study = _study(tmp_path, {"ema.decay": {"dist": "uniform", "low": 0.99, "high": 0.9999}})
    r = _run(str(study), "--check")
    assert r.returncode == 2
    assert "ema.enabled is false" in r.stderr and "Remove it from `parameters`" in r.stderr


def test_an_empty_space_and_a_misspelled_bound_exit_two(tmp_path):
    assert _run(str(_study(tmp_path, {})), "--check").returncode == 2
    bad = {
        "optimization.optimizer.learning_rate": {"dist": "loguniform", "low": "1e-5", "high": 1e-3}
    }
    r = _run(str(_study(tmp_path, bad)), "--check")
    assert r.returncode == 2 and "1.0e-05" in r.stderr

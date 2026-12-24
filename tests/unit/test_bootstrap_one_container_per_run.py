"""``build_container`` builds the process-global container once per ledger run.

A second build inside one run would silently displace the services the run already
holds; a build for a new run shuts the previous run's services down first.
"""

from __future__ import annotations

import pytest

from spectramr import bootstrap
from spectramr.config.settings import TrainingSettings
from spectramr.core.execution_ledger import ExecutionLedger
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.di.di_container import init_container


def _settings(tmp_path) -> TrainingSettings:
    return TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {"sinks": {"dir": str(tmp_path / "logs")}},
            "checkpoint": {},
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "l1", "weight": 1.0}],
            },
            "training": {
                "strategy_class": "reconstruction",
                "output_dir": str(tmp_path),
                "epochs": 1,
            },
        }
    )


class _Closable:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class _IStub:
    pass


class _IStubAlias:
    pass


def test_a_second_build_within_one_run_raises_and_names_the_run(tmp_path):
    settings = _settings(tmp_path)
    ExecutionLedger.begin_run(source="arm_a.yaml")
    bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)
    with pytest.raises(ConfigurationError, match=r"arm_a\.yaml"):
        bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)


def test_an_undeclared_caller_is_held_to_the_same_rule(tmp_path):
    settings = _settings(tmp_path)
    ExecutionLedger.reset()
    bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)
    with pytest.raises(ConfigurationError):
        bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)


def test_a_new_run_shuts_the_previous_runs_services_down_once(tmp_path):
    settings = _settings(tmp_path)
    ExecutionLedger.begin_run(source="run_1")
    bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)
    stub = _Closable()
    container = init_container()
    container.register(_IStub, stub)
    container.register(_IStubAlias, stub)

    ExecutionLedger.begin_run(source="run_2")
    bootstrap.build_container(settings, device="cpu", run_dir=tmp_path)

    assert stub.closed == 1
    assert not container.has_service(_IStub)

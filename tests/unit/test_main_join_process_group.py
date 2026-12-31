"""``train`` under ``torchrun`` joins the process group its strategy needs."""

import argparse
from types import SimpleNamespace

import pytest

from spectramr import main as main_mod

_TORCHRUN = ("RANK", "WORLD_SIZE", "MASTER_ADDR")


def _settings(strategy):
    return SimpleNamespace(parallel=SimpleNamespace(strategy=strategy))


@pytest.mark.parametrize(
    ("strategy", "launched", "joins"),
    [
        ("deepspeed", True, True),
        ("ddp", True, True),
        ("none", True, False),
        ("dp", True, False),
        ("deepspeed", False, False),
    ],
)
def test_join_needs_torchrun_and_a_group_strategy(monkeypatch, strategy, launched, joins):
    for name in _TORCHRUN:
        monkeypatch.delenv(name, raising=False)
        if launched:
            monkeypatch.setenv(name, "0")
    assert main_mod._must_join_process_group(_settings(strategy)) is joins


def test_seed_device_and_status_reach_the_distributed_path(monkeypatch):
    seen = {}

    def fake_run(**kwargs):
        seen.update(kwargs)
        return {"success": True}

    monkeypatch.setattr("spectramr.pipelines.distributed.run_distributed_training", fake_run)
    main_mod._train_in_process_group(
        argparse.Namespace(
            config="arm.yaml", override=["a=1"], seed=0, device="cuda", allow_status="inert"
        )
    )
    assert seen["overrides"] == ["a=1", "run.seed=0", "run.device=cuda"]
    assert seen["allow_status"] == "inert"


def test_a_returned_failure_exits_nonzero(monkeypatch):
    monkeypatch.setattr(
        "spectramr.pipelines.distributed.run_distributed_training",
        lambda **k: {"success": False, "error": "boom"},
    )
    args = argparse.Namespace(config="arm.yaml", override=None, seed=None, device=None)
    with pytest.raises(SystemExit) as exc:
        main_mod._train_in_process_group(args)
    assert exc.value.code == 1

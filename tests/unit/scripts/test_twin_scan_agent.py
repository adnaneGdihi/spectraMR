"""The protocol's runs are arms the schema accepts, and its table pairs the cases."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

from spectramr.config.schemas.training.scan_agent import ScanAgentSchema

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "twin_scan_agent", ROOT / "scripts/evaluation/twin_scan_agent.py"
)
assert _SPEC and _SPEC.loader
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


@pytest.mark.parametrize(
    "stage, algorithm, state",
    [("mapper", "ppo", "settings"), *(("agent", a, s) for a, s in script.AGENTS)],
)
def test_every_run_is_a_valid_arm(stage, algorithm, state, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    d = script.variant("out", stage, 1, algorithm, state, "mapper.safetensors")
    agent = ScanAgentSchema(**d["training"]["multi_parameter"]["scan_agent"])
    assert agent.scanners == ["nominal"] and list(d["data"]["scanner_twin"]["scanners"]) == [
        "nominal"
    ]
    assert d["optimization"]["gradient"]["clip"]["enabled"] or stage == "mapper"
    if stage == "agent":
        assert agent.state == state and set(agent.baselines) == set(script.BASELINES)
    else:
        assert agent.joint and agent.mapper_replay == 256


def test_the_table_pairs_cases_and_counts_the_missing_seeds(tmp_path) -> None:
    run = tmp_path / "ppo_settings_s1" / "test"
    run.mkdir(parents=True)
    names = ["policy", *script.BASELINES]
    with (run / "per_slice_metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, ["subject_id", *(f"val_agent_{n}_error" for n in names)])
        writer.writeheader()
        for case, shift in (("a", 0.0), ("b", 0.1)):
            row = {f"val_agent_{n}_error": 0.3 + shift for n in names}
            writer.writerow({"subject_id": case, **row, "val_agent_policy_error": 0.2 + shift})
    out = script.table(tmp_path)
    assert "ppo state=settings: 1 of 3 seeds" in out
    assert "random         - policy +0.1000 se 0.0000 better on 2/2" in out

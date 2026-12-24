"""The seed-config migrator splices whole lines, never duplicates a key, and refuses what it cannot place."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_DIR = Path(__file__).resolve().parents[3] / "scripts" / "migrations"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location(
    "add_seed_config_to_corpus", _DIR / "add_seed_config_to_corpus.py"
)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)
arm, campaign = mig.splice_arm, mig.splice_campaign


def _run(text: str) -> dict:
    return yaml.safe_load(text)["run"]


def test_missing_run_block_is_appended_and_idempotent() -> None:
    text = "model: {}\nreporting:\n  x: 1  # keep\n"
    new, _, why = arm(text)
    assert (
        why is None and new.startswith(text) and _run(new) == {"seed": 42, "seeds": {"split": 42}}
    )
    assert arm(new) == (new, [], None)


def test_no_trailing_newline_is_handled() -> None:
    new, _, why = arm("model: {}")
    assert why is None and new.startswith("model: {}\n") and _run(new)["seeds"] == {"split": 42}


@pytest.mark.parametrize(
    ("run", "want"),
    [
        (
            "run:\n  seed: 43\n  device: cpu  # c\n",
            {"seed": 43, "device": "cpu", "seeds": {"split": 42}},
        ),
        ("run:\n  device: cpu\n", {"seed": 42, "device": "cpu", "seeds": {"split": 42}}),
        (
            "run:\n  seed: 44\n  seeds:\n    sampler: 0\n",
            {"seed": 44, "seeds": {"sampler": 0, "split": 42}},
        ),
        (
            "run:\n  seeds:\n    split: 42\n    mask: 7\n",
            {"seed": 42, "seeds": {"split": 42, "mask": 7}},
        ),
    ],
)
def test_existing_run_block_gains_only_the_missing_keys(run: str, want: dict) -> None:
    text = f"model: {{}}\n{run}undersampling:\n  r: 4\n"
    new, _, why = arm(text)
    assert why is None and _run(new) == want and yaml.safe_load(new)["undersampling"] == {"r": 4}
    old_lines = text.splitlines(keepends=True)
    assert [ln for ln in new.splitlines(keepends=True) if ln in old_lines] == old_lines
    assert arm(new)[1] == []


@pytest.mark.parametrize(
    "text",
    [
        "seed: 42\nrun:\n  device: cpu\n",
        "training:\n  seed: 3\n",
        "run: {seed: 42}\n",
        "run:\n  seeds: {sampler: 0}\n",
        "run:\n  seeds:\n    split: 7\n",
        "a: 1\n---\nb: 2\n",
        "run:\n  seed: 1\n  seed: 2\n",
    ],
)
def test_unplaceable_files_are_reported_and_untouched(text: str) -> None:
    new, added, why = arm(text)
    assert why and new == text and added == []


def test_campaign_without_overrides_gets_one_block_before_the_experiments_comment() -> None:
    text = "name: c\n\n# arms below\nexperiments:\n- name: a\n"
    new, _, why = campaign(text)
    assert why is None and yaml.safe_load(new)["config_overrides"] == {"run.seeds.split": 42}
    assert new.index("config_overrides") < new.index("# arms below") < new.index("experiments:")
    assert campaign(new) == (new, [], None)


def test_campaign_with_overrides_gets_the_key_inside_the_block() -> None:
    text = "name: c\nconfig_overrides:\n  training.enable_cudnn: false  # why\nexperiments: []\n"
    new, _, why = campaign(text)
    assert why is None
    assert yaml.safe_load(new)["config_overrides"] == {
        "training.enable_cudnn": False,
        "run.seeds.split": 42,
    }
    assert "  # why\n  run.seeds.split: 42\nexperiments" in new


def test_campaign_conflicting_or_anchorless_is_reported() -> None:
    assert campaign("config_overrides:\n  run.seeds.split: 7\nexperiments: []\n")[2]
    assert campaign("name: c\n")[2]


def test_a_campaign_with_an_operation_is_left_alone() -> None:
    text = (
        "name: c\nstage_groups:\n  - name: s\n    experiments:\n"
        "      - {name: op, config: o.yaml, kind: operation}\n"
    )
    assert campaign(text) == (text, [], None)

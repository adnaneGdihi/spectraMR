"""Every kspace_filling arm trains on the same number of samples and selects on fixed batches.

Arms that run batch 1 x accumulation 4 (for memory) used to share the 2 x 2 arms'
70000-iteration budget, so they saw half the samples and half the optimizer steps,
and every delta against them carried that difference. The budget and the validation
cadence are counted in loader iterations, so each must be equal across arms once
multiplied by the batch size. Validation must not shuffle:
the selector averages per-batch metrics, and a reshuffled pairing makes it move
between selection points without the model changing. The three baselines follow
their own papers' protocols and are exempt. An arm whose horizon is its treatment (the midring
T=35 ladder) declares ``metadata.tags.sample_budget`` with a reason and is held to that value.
These tests read YAML; none builds a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.utils.corpus import tracked_yamls

_INPROGRESS = Path(__file__).resolve().parents[3] / "experiments" / "inprogress"
_TREES = ("kspace_filling", "kspace_filling_fastmri_brain", "kspace_filling_fastmri_knee")

#: Loader-iteration counters that must scale with the batch size, as dotted paths.
_ITERATION_COUNTERS = ("training.max_iterations", "validation.schedule.interval_steps")


def _get(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        node = node.get(key) if isinstance(node, dict) else None
    return node


def _arms(tree: str) -> dict[Path, dict]:
    out = {}
    for path in tracked_yamls(_INPROGRESS / tree):
        if "baseline_" in path.name:
            continue
        cfg = yaml.safe_load(path.read_text())
        if isinstance(cfg, dict) and _get(cfg, "training.max_iterations"):
            out[path] = cfg
    return out


def _global_batch(cfg: dict) -> int:
    # Per-rank batch x ranks; the launcher refuses a run whose ranks contradict these.
    ranks = int(_get(cfg, "parallel.num_devices") or 1) * int(_get(cfg, "parallel.num_nodes") or 1)
    return int(_get(cfg, "data.loader.batch_size")) * ranks


def _sample_counts(cfg: dict) -> dict[str, int]:
    batch = _global_batch(cfg)
    return {path: int(_get(cfg, path)) * batch for path in _ITERATION_COUNTERS}


def _declared_budget(cfg: dict) -> tuple[int | None, str | None]:
    """An arm whose horizon is its treatment declares the training budget it runs, with why."""
    budget = _get(cfg, "metadata.tags.sample_budget")
    return (None if budget is None else int(budget)), _get(cfg, "metadata.tags.sample_budget_reason")


def _budget_violations(arms: dict[Path, dict]) -> list[str]:
    counts = {path: _sample_counts(cfg) for path, cfg in arms.items()}
    undeclared = [path for path in counts if _declared_budget(arms[path])[0] is None]
    reference = counts[undeclared[0]] if undeclared else next(iter(counts.values()))
    problems = []
    for path, per_arm in counts.items():
        budget, reason = _declared_budget(arms[path])
        if budget is not None and not reason:
            problems.append(f"{path.name}: declares sample_budget={budget} without sample_budget_reason")
        for key, value in per_arm.items():
            # A declaration moves the training budget only; the validation cadence stays shared.
            expected = budget if budget is not None and key == "training.max_iterations" else reference[key]
            if value != expected:
                problems.append(
                    f"{path.name}: {key}={value // _global_batch(arms[path])} "
                    f"iterations x global batch = {value} samples, not {expected}"
                )
    return problems


@pytest.mark.parametrize("tree", _TREES)
def test_every_arm_sees_the_same_samples(tree: str) -> None:
    arms = _arms(tree)
    if not arms:
        pytest.skip(f"{tree} not present")
    assert not _budget_violations(arms)


@pytest.mark.parametrize("tree", _TREES)
def test_validation_batches_are_fixed(tree: str) -> None:
    shuffled = [
        path.name
        for path, cfg in _arms(tree).items()
        if _get(cfg, "validation.loader.shuffle") is not False
    ]
    assert not shuffled, f"validation.loader.shuffle is not false on {shuffled}"


def _arm(batch: int, iterations: int, interval: int, num_devices: int | None = None) -> dict:
    arm: dict = {
        "data": {"loader": {"batch_size": batch}},
        "training": {"max_iterations": iterations},
        "validation": {"schedule": {"interval_steps": interval}},
    }
    if num_devices is not None:
        arm["parallel"] = {"num_devices": num_devices}
    return arm


def _declaring(arm: dict, budget: int, reason: str | None = "horizon is the treatment") -> dict:
    tags = {"sample_budget": budget, **({"sample_budget_reason": reason} if reason else {})}
    return {**arm, "metadata": {"tags": tags}}


def test_a_declared_budget_is_checked_against_its_own_value() -> None:
    """PLANTED: a declared horizon passes only at the declared value, and only with a reason."""
    ref = _arm(4, 105000, 7500)
    ok = {Path("a.yaml"): ref, Path("b.yaml"): _declaring(_arm(4, 157500, 7500), 630000)}
    assert _budget_violations(ok) == []
    wrong_value = {Path("a.yaml"): ref, Path("b.yaml"): _declaring(_arm(4, 150000, 7500), 630000)}
    assert len(_budget_violations(wrong_value)) == 1
    no_reason = {Path("a.yaml"): ref, Path("b.yaml"): _declaring(_arm(4, 157500, 7500), 630000, reason=None)}
    assert len(_budget_violations(no_reason)) == 1
    # The declaration does not excuse a different validation cadence.
    cadence = {Path("a.yaml"): ref, Path("b.yaml"): _declaring(_arm(4, 157500, 10000), 630000)}
    assert len(_budget_violations(cadence)) == 1


def test_an_undeclared_long_horizon_is_still_caught() -> None:
    """PLANTED: the midring arms' 157500 x 4 without the declaration."""
    arms = {Path("a.yaml"): _arm(4, 105000, 7500), Path("b.yaml"): _arm(4, 157500, 7500)}
    assert len(_budget_violations(arms)) == 1


def test_a_two_gpu_arm_counts_both_ranks() -> None:
    """PLANTED: batch 2 on 2 GPUs at 70000 iterations is the 4 x 1 budget, not the 2 x 1 one."""
    one_gpu = _arm(4, 70000, 10000)
    assert _budget_violations({Path("a.yaml"): one_gpu, Path("b.yaml"): _arm(2, 70000, 10000, num_devices=2)}) == []
    # The same arm without its rank declaration reads as half the samples.
    assert len(_budget_violations({Path("a.yaml"): one_gpu, Path("b.yaml"): _arm(2, 70000, 10000)})) == 2


def test_a_batch_one_arm_on_the_batch_two_budget_is_caught() -> None:
    """PLANTED: the shape this file exists for, on each counter."""
    good = {
        Path("a.yaml"): _arm(2, 70000, 10000),
        Path("b.yaml"): _arm(1, 140000, 20000),
    }
    assert _budget_violations(good) == []
    for planted in (_arm(1, 70000, 20000), _arm(1, 140000, 10000)):
        arms = {Path("a.yaml"): _arm(2, 70000, 10000), Path("b.yaml"): planted}
        assert len(_budget_violations(arms)) == 1, planted

"""``guard_and_stamp`` on a PDE build: the served draws and the ``synthetic_draws`` stamp follow
``run.seeds.split`` and hold still across ``run.seed``."""

from __future__ import annotations

from pathlib import Path

import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)

_ARM = (
    Path(__file__).parents[5] / "experiments/inprogress/cs_mno/pde_benchmarks/cs_mno_burgers.yaml"
)


def _build(seed: int, split: int) -> tuple[list, dict]:
    raw = yaml.safe_load(_ARM.read_text())
    raw["run"]["seed"], raw["run"]["seeds"]["split"] = seed, split
    raw["data"]["sampling"]["num_synthetic_samples"] = 2
    director = DataPipelineDirector(TrainingSettings.settings_from_dict(raw))
    director.build_dataloaders(num_workers=0, pin_memory=False)
    seeds = [
        r["synthetic_seed"] for side in ("train", "val") for r in director.served_records[side]
    ]
    return seeds, director.split_provenance.to_json()["synthetic_draws"]


def test_planted_two_run_seeds_with_one_split_seed_serve_the_same_draws() -> None:
    seeds_a, stamp_a = _build(seed=1, split=42)
    seeds_b, stamp_b = _build(seed=2, split=42)
    assert seeds_a == seeds_b
    assert stamp_a == stamp_b
    assert (stamp_a["root"], stamp_a["root_seed"]) == ("split", 42)


def test_planted_two_split_seeds_serve_different_draws() -> None:
    seeds_a, _ = _build(seed=1, split=42)
    seeds_b, stamp_b = _build(seed=1, split=43)
    assert not set(seeds_a) & set(seeds_b)
    assert stamp_b["root_seed"] == 43

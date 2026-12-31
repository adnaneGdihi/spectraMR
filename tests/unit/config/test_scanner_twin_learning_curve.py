"""The learning curve over simulated patients: its arms differ in the declared factors only."""

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects

REPO = Path(__file__).resolve().parents[3]
ARM = "experiments/inprogress/scanner_twin/scanner_twin_curve_{}.yaml"


def _arm(name: str) -> dict[str, Any]:
    arm = yaml.safe_load((REPO / ARM.format(name)).read_text())
    for key in ("metadata", "logging"):  # names and paths
        arm.pop(key)
    arm["training"].pop("output_dir")
    return arm


def _campaign(name: str) -> CampaignConfigSchema:
    path = REPO / f"experiments/campaigns/{name}.yaml"
    return CampaignConfigSchema.model_validate(yaml.safe_load(path.read_text()))


@pytest.fixture(scope="module")
def campaign():
    return _campaign("scanner_twin_learning_curve")


def test_the_arms_differ_in_the_real_people_only():
    none, some, all_ = (_arm(f"real{n}") for n in (0, 25, 100))
    assert some["data"]["mixed"]["real"]["split"].pop("few_shot") == {
        "num_subjects": 32,
        "seed": 42,
    }
    assert some == all_
    real = all_["data"].pop("mixed")["real"]
    assert none == all_
    alone = _arm("m4raw")
    assert alone.pop("data") == real
    all_.pop("data"), all_.pop("condition_controller")
    assert alone == all_


def test_every_run_takes_the_same_steps_and_the_pool_is_the_stated_one(campaign):
    runs = [r for r in campaign.stage_groups[0].experiments if r.tags["arm"][0] == "s"]
    classes = len(_arm("real0")["data"]["scanner_twin"]["patients"])
    cells = Counter()
    for run in runs:
        knobs = campaign.overrides_for(run)
        n, real = run.tags["arm"].split("_")
        assert set(knobs) == {
            "run.seeds.split", "data.scanner_twin.train_patients", "run.seed"
        }  # fmt: skip
        assert knobs["data.scanner_twin.train_patients"] * classes == int(n[1:])
        assert run.config == ARM.format(f"real{real[1:]}")
        cells[run.tags["arm"]] += 1
    assert cells == {f"s{n}_r{r}": 3 for n in (500, 2000, 8000) for r in (0, 25, 100)}


def test_the_controls_train_on_the_people_of_the_mixed_runs_alone(campaign):
    few = _arm("real25")["data"]["mixed"]["real"]["split"]["few_shot"]
    cells = Counter()
    for run in campaign.stage_groups[0].experiments:
        if (arm := run.tags["arm"])[0] == "s":
            continue
        knobs = campaign.overrides_for(run)
        assert run.name == f"{arm}_seed{knobs.pop('run.seed')}" and run.config == ARM.format(
            "m4raw"
        )
        assert knobs.pop("run.seeds.split") == 42
        prefix = "data.split.few_shot."
        asked = {k.removeprefix(prefix): v for k, v in knobs.items()}
        assert asked == {"real32": few, "real128": {}}[arm]
        cells[arm] += 1
    assert cells == {"real32": 3, "real128": 3}


def test_the_pilot_is_two_runs_of_the_campaign(campaign):
    pilot = _campaign("scanner_twin_learning_curve_pilot")
    full = {r.name: r for r in campaign.stage_groups[0].experiments}
    runs = pilot.stage_groups[0].experiments
    assert [r.name for r in runs] == ["s500_r0_seed0", "s8000_r100_seed0"]
    for run in runs:
        twin = full[run.name]
        assert (run.config, run.tags["arm"]) == (twin.config, twin.tags["arm"])
        assert pilot.overrides_for(run) == campaign.overrides_for(twin)


@pytest.mark.parametrize("name", ["real0", "real25", "real100"])
def test_the_simulated_side_is_served(name):
    assert scanner_twin_defects(DataConfigSchema.model_validate(_arm(name)["data"])) == []

"""Campaign schema: a seeded arm must have a replicate partner at load."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.schemas.campaign import (
    CampaignConfigSchema,
    CampaignExperimentSchema,
    override_assignments,
)


def _exp(name: str, enabled: bool = True, **tags: str) -> CampaignExperimentSchema:
    return CampaignExperimentSchema(name=name, config=f"{name}.yaml", tags=tags, enabled=enabled)


def test_lone_seeded_arm_is_rejected_at_load():
    with pytest.raises(ValueError, match="alone in their replicate group"):
        CampaignConfigSchema(name="c", experiments=[_exp("cyclegan_s42", seed="42", arm="cg")])


def test_lone_seed_arm_named_by_its_suffix_is_rejected():
    with pytest.raises(ValueError, match="\\['cg'\\]"):
        CampaignConfigSchema(name="c", experiments=[_exp("cg_seed42", seed="42")])


def test_a_disabled_partner_does_not_make_a_pair():
    with pytest.raises(ValueError, match="alone in their replicate group"):
        CampaignConfigSchema(
            name="c",
            experiments=[
                _exp("cg_seed42", seed="42"),
                _exp("cg_seed43", enabled=False, seed="43"),
            ],
        )


def test_a_replicate_pair_loads():
    campaign = CampaignConfigSchema(
        name="c",
        experiments=[_exp("cg_seed42", seed="42"), _exp("cg_seed43", seed="43")],
    )
    assert {e.replicate_group for e in campaign.experiments} == {"cg"}


def test_unseeded_arms_are_not_replicates():
    campaign = CampaignConfigSchema(name="c", experiments=[_exp("plain"), _exp("other")])
    assert len(campaign.experiments) == 2


def test_config_overrides_are_refused_outside_sequential_execution():
    arm = {"name": "a", "config": "a.yaml", "config_overrides": {"training.max_iterations": 0}}
    with pytest.raises(ValueError, match="config_overrides"):
        CampaignConfigSchema.model_validate(
            {"name": "c", "description": "", "execution": "array", "experiments": [arm]}
        )
    loaded = CampaignConfigSchema.model_validate(
        {
            "name": "c",
            "description": "",
            "execution": "sequential",
            "stage_groups": [{"name": "s", "experiments": [arm]}],
        }
    )
    assert loaded.stage_groups[0].experiments[0].config_overrides == {"training.max_iterations": 0}


# ── campaign-level config_overrides ───────────────────────────────

_REPO = Path(__file__).resolve().parents[4]
_KSPACE_CAMPAIGNS = (
    "kspace_filling_m4raw_cohort",
    "kspace_filling_m4raw_pilot",
    "kspace_filling_m4raw_plateau_screen",
)


def _campaign(overrides: dict, **extra) -> CampaignConfigSchema:
    return CampaignConfigSchema.model_validate(
        {"name": "c", "experiments": [{"name": "a", "config": "a.yaml"}],
         "config_overrides": overrides, **extra}
    )


def test_campaign_override_on_a_declared_field_loads():
    assert _campaign({"training.enable_cudnn": False}).config_overrides == {
        "training.enable_cudnn": False
    }


def test_campaign_without_overrides_defaults_to_empty():
    assert CampaignConfigSchema(name="c", experiments=[_exp("a")]).config_overrides == {}


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("training.enable_cudn", False, "'training.enable_cudn'.*not a declared field"),
        ("training.enable_cudnn", "maybe", "'training.enable_cudnn'='maybe' is not valid"),
        ("training", 1, "names a config block"),
        ("training.enable_cudnn.x", 1, "not a config block"),
        # Field constraints (ge/gt), which a bare-annotation check dropped.
        ("data.loader.batch_size", 0, "'data.loader.batch_size'='0' is not valid"),
        ("validation.schedule.interval_steps", 0, "interval_steps'='0' is not valid"),
        ("training.curriculum_start_timestep", 0, "curriculum_start_timestep'='0' is not valid"),
    ],
)
def test_campaign_override_that_is_not_a_valid_leaf_raises(key, value, match):
    with pytest.raises(ValueError, match=match):
        _campaign({key: value})


def test_a_name_only_the_extra_allow_training_block_would_accept_is_refused():
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    accepted = TrainingStrategyConfigSchema.model_validate({"some_undeclared_knob": True})
    assert accepted.model_extra == {"some_undeclared_knob": True}
    with pytest.raises(ValueError, match="not a declared field"):
        _campaign({"training.some_undeclared_knob": True})


def test_a_retired_legacy_key_is_refused_naming_the_canonical_path():
    with pytest.raises(ValueError, match=r"was renamed to `optimization\.optimizer\.learning_rate`"):
        _campaign({"optimization.learning_rate": 1e-4})


def test_the_canonical_key_for_a_retired_leaf_is_accepted():
    assert _campaign({"optimization.optimizer.learning_rate": 1e-4}).config_overrides


def test_entry_overrides_go_through_the_same_validator():
    with pytest.raises(ValueError, match="not a declared field"):
        CampaignExperimentSchema(
            name="a", config="a.yaml", config_overrides={"training.enable_cudn": False}
        )


def test_override_on_a_swept_ablation_path_raises():
    axis = {"config_path": "training.max_iterations", "values": [1, 2]}
    with pytest.raises(ValueError, match="ablation axis"):
        _campaign({"training.max_iterations": 3}, ablation_axes=[axis])


def test_entry_override_wins_over_the_campaign_override():
    arm = {
        "name": "a",
        "config": "a.yaml",
        "config_overrides": {"training.max_iterations": 7},
    }
    campaign = CampaignConfigSchema.model_validate(
        {
            "name": "c",
            "execution": "sequential",
            "config_overrides": {"training.max_iterations": 3, "training.enable_cudnn": False},
            "stage_groups": [{"name": "s", "experiments": [arm]}],
        }
    )
    merged = campaign.overrides_for(campaign.stage_groups[0].experiments[0])
    assert merged == {"training.max_iterations": 7, "training.enable_cudnn": False}
    assert override_assignments(merged) == [
        "training.max_iterations=7",
        "training.enable_cudnn=False",
    ]


@pytest.mark.parametrize("campaign_name", _KSPACE_CAMPAIGNS)
def test_kspace_campaigns_resolve_cudnn_off_for_an_arm(campaign_name):
    """The arm resolves the way its task does: load the YAML, then apply the forwarded overrides."""
    from spectramr.config.overrides import apply_overrides
    from spectramr.config.settings import TrainingSettings

    campaign = CampaignConfigSchema.from_yaml(
        str(_REPO / "experiments" / "campaigns" / f"{campaign_name}.yaml")
    )
    arm = campaign.enabled_experiments[-1]
    settings = TrainingSettings.from_yaml(str(_REPO / arm.config))
    resolved = apply_overrides(settings, override_assignments(campaign.overrides_for(arm)))
    assert resolved.training.enable_cudnn is False

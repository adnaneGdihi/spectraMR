"""``run.seeds`` and ``training.deterministic``: the closed key set, strict ints, the determinism enum."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.config.settings import TrainingSettings
from spectramr.core.seed_streams import STREAM_SPECS, SeedStream
from spectramr.core.seeding import Determinism, SeedPlan
from spectramr.domain.exceptions import ConfigurationError

pytestmark = pytest.mark.unit


def _settings(**blocks):
    base = {
        "data": {"train_path": "/tmp/t", "val_path": "/tmp/v"},
        "optimization": {"optimizer": {"learning_rate": 1e-4}},
        "logging": {},
        "model": {"model_type": "unet"},
    }
    return TrainingSettings.settings_from_dict({**base, **blocks})


def test_keys_are_the_split_plus_the_user_facing_streams() -> None:
    user = {STREAM_SPECS[s].seeds_key or s.value for s in SeedStream if STREAM_SPECS[s].user_facing}
    assert set(RunSeedsSchema.model_fields) == {"split", "strict"} | user


def test_defaults_split_is_42_and_streams_are_derived() -> None:
    seeds = RunSeedsSchema()
    assert seeds.split == 42
    assert all(getattr(seeds, k) is None for k in RunSeedsSchema.model_fields if k not in ("split", "strict"))
    assert seeds.strict is False


@pytest.mark.parametrize(
    "bad", [{"mask": True}, {"mask": 1.5}, {"mask": -1}, {"nope": 1}, {"split": None}]
)
def test_bad_values_and_unknown_keys_raise(bad) -> None:
    with pytest.raises(ValidationError):
        RunSeedsSchema(**bad)


def test_run_seeds_reach_the_plan() -> None:
    s = _settings(run={"seed": 0, "seeds": {"split": 7, "noise": 3}})
    plan = SeedPlan.from_settings(s, data_rank=2)
    assert (plan.master, plan.split, plan.data_rank, plan.overrides) == (0, 7, 2, (("noise", 3),))


@pytest.mark.parametrize("declared", ["warn", "off", "strict"])
def test_determinism_accepts_the_enum(declared) -> None:
    assert _settings(training={"deterministic": declared}).training.deterministic == declared


@pytest.mark.parametrize(("declared", "spelling"), [(True, "warn"), (False, '"off"')])
def test_determinism_rejects_the_legacy_boolean(declared, spelling) -> None:
    # The corpus was migrated; a boolean now names the key, the old value and the new spelling.
    with pytest.raises(ConfigurationError, match=rf"training\.deterministic: {str(declared).lower()}.*{spelling}"):
        _settings(training={"deterministic": declared})


def test_determinism_defaults_to_off_and_rejects_unknown_values() -> None:
    assert _settings(training={}).training.deterministic is Determinism.OFF
    with pytest.raises(ValidationError, match="determinism"):
        _settings(training={"deterministic": "loose"})

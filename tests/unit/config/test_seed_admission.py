"""``run.seeds.strict`` refuses an arm that sets a seed field the handler does not control."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from spectramr.config.seed_admission import refuse_uncontrolled_seeds, uncontrolled_seed_fields_set
from spectramr.config.settings import TrainingSettings
from spectramr.core.seed_streams import UNCONTROLLED_SEED_FIELDS

pytestmark = pytest.mark.unit

# Where each registered field lives in an arm's YAML.
_PLANTS = {
    "AccelerationConfigSchema.mask_seed": {"undersampling": {"mask_seed": 42}},
    "SSDUTrainingConfigSchema.split_seed": {"training": {"ssdu": {"split_seed": 0}}},
    "AmbientTrainingConfigSchema.split_seed": {"training": {"ambient": {"split_seed": 0}}},
    "TrainingConfigEquivariantImaging.split_seed": {
        "training": {"equivariant_imaging": {"split_seed": 0}}
    },
}


def _settings(strict: bool, **blocks):
    base = {
        "data": {"train_path": "/tmp/t", "val_path": "/tmp/v"},
        "optimization": {"optimizer": {"learning_rate": 1e-4}},
        "logging": {},
        "model": {"model_type": "unet"},
        "run": {"seeds": {"strict": strict}},
    }
    return TrainingSettings.settings_from_dict({**base, **blocks})


def test_every_registered_field_has_a_planted_arm() -> None:
    assert set(_PLANTS) == set(UNCONTROLLED_SEED_FIELDS)


@pytest.mark.parametrize("key", sorted(_PLANTS))
def test_strict_refuses_each_registered_field_naming_it(key: str) -> None:
    settings = _settings(True, **_PLANTS[key])
    field = key.split(".")[1]
    with pytest.raises(ValueError, match=field) as exc:
        refuse_uncontrolled_seeds(settings)
    spec = UNCONTROLLED_SEED_FIELDS[key]
    assert (f"run.seeds.{spec.seeds_key}" if spec.seeds_key else "not reproducible") in str(
        exc.value
    )


@pytest.mark.parametrize("key", sorted(_PLANTS))
def test_not_strict_admits_each_registered_field(key: str) -> None:
    refuse_uncontrolled_seeds(_settings(False, **_PLANTS[key]))


def test_an_arm_declaring_none_of_them_is_admitted_when_strict() -> None:
    refuse_uncontrolled_seeds(_settings(True))


def test_a_default_valued_field_the_arm_never_set_is_not_a_declaration() -> None:
    assert uncontrolled_seed_fields_set(_settings(True, training={"ssdu": {"num_masks": 1}})) == []


def test_the_walk_finds_a_field_inside_a_list_and_a_dict() -> None:
    class SSDUTrainingConfigSchema(BaseModel):
        split_seed: int = 0

    class Holder(BaseModel):
        items: list[SSDUTrainingConfigSchema]
        by_name: dict[str, SSDUTrainingConfigSchema]

    holder = Holder(
        items=[SSDUTrainingConfigSchema(split_seed=1)],
        by_name={"a": SSDUTrainingConfigSchema(split_seed=2)},
    )
    found = [path for path, _ in uncontrolled_seed_fields_set(holder)]
    assert found == ["items[0].split_seed", "by_name.a.split_seed"]

"""Every renamed-parameter record matches its constructor, refuses the old key and lifts it.

Planted per record: a constructor still declaring the old name, one not declaring the new one,
an authored YAML with the old key, and a run snapshot carrying it.
"""

from __future__ import annotations

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.kwarg_renames import RENAME_ENTRIES
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    misplaced_model_kwargs,
    relocation_for,
)
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from spectramr.models.constructor_schema import model_constructor_schema
from spectramr.models.init_registry import populate_model_registry
from tests.utils.minimal_settings import _FIXTURE_DIR

_PAIRS = [(old, rec, m) for old, recs in RENAME_ENTRIES.items() for rec in recs for m in rec.models]


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize(
    ("old", "rec", "model_type"), _PAIRS, ids=lambda v: getattr(v, "canonical", v)
)
def test_the_constructor_names_the_new_parameter_and_not_the_old(old, rec, model_type) -> None:
    schema = model_constructor_schema(model_type)
    assert schema.declares(rec.canonical), f"{model_type} does not take {rec.canonical}"
    assert not schema.declares(old), f"{model_type} still takes {old}"
    assert relocation_for(old, model_type) is rec


def _settings(model_type: str, model_kwargs: dict) -> TrainingSettings:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {"model_type": model_type, "model_kwargs": model_kwargs}
    return TrainingSettings.settings_from_dict(base)


@pytest.mark.parametrize(
    ("old", "rec"),
    [(old, rec) for old, recs in RENAME_ENTRIES.items() for rec in recs],
    ids=lambda v: getattr(v, "canonical", v),
)
def test_the_old_key_is_refused_and_a_snapshot_lifts_it(old, rec) -> None:
    model_type = rec.models[0]
    settings = _settings(model_type, {old: 1})
    assert old in misplaced_model_kwargs(settings)
    declared = settings.model_dump(mode="json", exclude_unset=True)
    lifted = relocate_snapshot_model_kwargs(declared, settings, "snapshot")
    assert lifted["model"]["model_kwargs"] == {rec.canonical: 1}

"""The creator of the ``solver_items`` route."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from tests.unit.data import _solver_items as items


def _build(manifest, **update):
    settings = TrainingSettings.from_yaml(items.ARM)
    data = settings.data
    data = data.model_copy(
        update={
            "source": data.source.model_copy(update={"index_path": str(manifest)}),
            "staging": data.staging.model_copy(update={"mode": "off"}),
            "solver_items": data.solver_items.model_copy(update={"score": ["md"]}),
            **update,
        }
    )
    plan = SeedPlan.for_data(settings)
    return DatasetInstantiator.create_datasets(data, [], [], None, None, seed_plan=plan)


def test_a_whole_pool_split_scores_every_item(tmp_path) -> None:
    train, val = _build(items.write(tmp_path, items.dti(), count=3))
    assert (len(train), len(val)) == (0, 3)
    assert "solver_array_directions" in val[0]


def test_planted_a_declared_transform_stops_the_build(tmp_path) -> None:
    processing = TrainingSettings.from_yaml(items.ARM).data.processing
    processing = processing.model_copy(update={"enable_log_scaling": True})
    with pytest.raises(ValueError, match="enable_log_scaling"):
        _build(items.write(tmp_path, items.dti()), processing=processing)

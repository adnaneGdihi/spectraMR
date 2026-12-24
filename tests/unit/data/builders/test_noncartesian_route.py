"""The creator of the ``noncartesian_samples`` route."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from tests.unit.data._noncartesian_slice import write_slices
from tests.unit.data.plane_spec.test_noncartesian_options import ARM


def _build(manifest, **update):
    settings = TrainingSettings.from_yaml(ARM)
    data = settings.data
    data = data.model_copy(
        update={
            "source": data.source.model_copy(update={"index_path": str(manifest)}),
            "staging": data.staging.model_copy(update={"mode": "off"}),
            **update,
        }
    )
    plan = SeedPlan.for_data(settings)
    return DatasetInstantiator.create_datasets(data, [], [], None, None, seed_plan=plan)


def test_a_whole_pool_split_scores_every_slice(tmp_path) -> None:
    train, val = _build(write_slices(tmp_path, count=3))
    assert (len(train), len(val)) == (0, 3)


def test_planted_a_declared_transform_stops_the_build(tmp_path) -> None:
    processing = TrainingSettings.from_yaml(ARM).data.processing
    processing = processing.model_copy(update={"enable_image_normalization": True})
    with pytest.raises(ValueError, match=r"does not apply data\.processing\.normalization_type"):
        _build(write_slices(tmp_path), processing=processing)

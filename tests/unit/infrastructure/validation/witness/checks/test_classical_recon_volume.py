"""Planted violations for the volume rules, read directly and through the witness's defect list."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.utils import domain_inference
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.infrastructure.validation.witness.checks.classical_recon_volume import volume_defects
from spectramr.models.generators.classical_recon_volumes import geometry_parameters
from tests.unit.infrastructure.validation.witness.checks.test_classical_recon_checks import (
    _FIT,
    _quantitative,
)

_GEOMETRY = ((1.0, 1.0, 2.0), (0.0, 0.0, 1.0))
_QSM = {
    **_FIT,
    "name": "qsm_x",
    "coupled": ["slice"],
    "required": ["mask"],
    "outputs": [("chi", "float32", "as_input")],
    "arrays": {},
    "parameters": dict.fromkeys(geometry_parameters(*_GEOMETRY)),
}


def _settings():
    settings = _quantitative(targets=("chi",))
    block = settings.data.quantitative
    block.voxel_size_mm, block.field_direction = _GEOMETRY
    settings.model.spatial_dims = 3
    settings.validation.loader = SimpleNamespace(batch_size=1)
    settings.validation.per_batch_rows = False
    settings.model.model_kwargs = {}
    return settings


@pytest.fixture(autouse=True)
def _images(monkeypatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)


def test_a_stated_volume_arm_has_no_defect_and_needs_no_sampling_mask() -> None:
    assert crc.classical_recon_defects(_settings(), _QSM) == []


def test_planted_two_volumes_in_a_scored_batch() -> None:
    settings = _settings()
    settings.validation.loader.batch_size = 2
    [(key, message)] = volume_defects(settings, _QSM)
    assert key == "validation.loader.batch_size" and "one volume per batch" in message


def test_planted_rows_that_feed_the_solver_single_slices() -> None:
    settings = _settings()
    settings.validation.per_batch_rows = True
    assert [k for k, _ in volume_defects(settings, _QSM)] == ["validation.per_batch_rows"]


@pytest.mark.parametrize(("meta", "rank"), [(_QSM, 2), (_FIT, 3)])
def test_planted_slices_for_a_volume_method_and_the_reverse(meta, rank) -> None:
    settings = _settings() if meta is _QSM else _quantitative()
    settings.model.spatial_dims = rank
    [(key, message)] = crc.classical_recon_defects(settings, meta)
    assert key == "model.spatial_dims" and message.endswith(f"{5 - rank}.")


def test_planted_a_volume_method_without_the_susceptibility_route() -> None:
    settings = _quantitative(targets=("t2",))
    settings.model.spatial_dims = 3
    settings.validation.loader = SimpleNamespace(batch_size=1)
    settings.validation.per_batch_rows = False
    settings.data.quantitative.voxel_size_mm = settings.data.quantitative.field_direction = None
    defects = crc.classical_recon_defects(settings, _QSM)
    assert any(k == "data.dataset_type" and "[chi]" in m for k, m in defects)

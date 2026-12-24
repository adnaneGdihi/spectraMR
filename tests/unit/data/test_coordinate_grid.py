"""Phase 4f Amendment I — CoordinateGridTransform + schema."""
from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data import (
    CoordinateEmissionConfigSchema,
    DataConfigSchema,
)
import spectramr.data.plane as tio
from spectramr.data.plane.project.coordinate_grid import CoordinateGridTransform


# ── Schema ──────────────────────────────────────────────────────────────────


def test_coordinate_emission_defaults() -> None:
    cfg = CoordinateEmissionConfigSchema()
    assert cfg.enabled is False
    assert cfg.normalize is True
    assert cfg.include_batch_dim is True


def test_data_config_threads_emit_coordinates_block() -> None:
    cfg = DataConfigSchema(
        emit_coordinates={
            "enabled": True,
            "normalize": False,
            "include_batch_dim": False,
        }
    )
    assert cfg.emit_coordinates.enabled is True
    assert cfg.emit_coordinates.normalize is False


# ── Grid construction ──────────────────────────────────────────────────────












# ── Transform on a TorchIO Subject ─────────────────────────────────────────


def test_transform_disabled_is_noop() -> None:
    """When config.enabled=False, the Subject must be returned unchanged."""
    cfg = CoordinateEmissionConfigSchema()  # disabled
    subj = tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))
    out = CoordinateGridTransform(cfg)(subj)
    assert "coords" not in out


def test_transform_appends_coords_and_resolution() -> None:
    cfg = CoordinateEmissionConfigSchema(enabled=True)
    subj = tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))
    out = CoordinateGridTransform(cfg)(subj)
    assert "coords" in out
    assert "coord_resolution" in out
    assert out["coord_resolution"] == (4, 4, 2)


def test_transform_include_batch_dim_adds_leading_dim() -> None:
    cfg = CoordinateEmissionConfigSchema(enabled=True, include_batch_dim=True)
    subj = tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))
    out = CoordinateGridTransform(cfg)(subj)
    # Shape: (1, ndim, *spatial) = (1, 3, 4, 4, 2)
    assert out["coords"].shape == (1, 3, 4, 4, 2)


def test_transform_without_batch_dim() -> None:
    cfg = CoordinateEmissionConfigSchema(enabled=True, include_batch_dim=False)
    subj = tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))
    out = CoordinateGridTransform(cfg)(subj)
    assert out["coords"].shape == (3, 4, 4, 2)


def test_transform_handles_missing_input_gracefully() -> None:
    """No 'input' key ⇒ no-op (don't crash)."""
    cfg = CoordinateEmissionConfigSchema(enabled=True)
    subj = tio.Subject(target=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))
    out = CoordinateGridTransform(cfg)(subj)
    # No 'coords' added since there was no 'input' to size against.
    assert "coords" not in out

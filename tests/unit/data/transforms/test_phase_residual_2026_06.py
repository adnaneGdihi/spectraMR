"""Tests for ``PhaseResidualTransform`` (inverse-Bloch phase_residual producer).

Resolves the 2026-06 audit finding "phase-residual loss dead — no key producer":
the transform emits a ``phase_residual`` image (background-removed measured
phase) that ``InverseBlochPhaseStrategy``'s smoothness prior consumes.
"""
from __future__ import annotations

import math

import pytest
import torch

from spectramr.data.plane.project.phase_residual import PhaseResidualTransform


class _Img:
    def __init__(self, data: torch.Tensor) -> None:
        self._d = data

    @property
    def data(self) -> torch.Tensor:
        return self._d

    def set_data(self, d: torch.Tensor) -> None:
        self._d = d


class _Subj(dict):
    def add_image(self, image: object, name: str) -> None:
        self[name] = image


def _apply(z: torch.Tensor, kernel_size: int = 3) -> _Subj:
    subj = _Subj({"input": _Img(z.clone())})
    PhaseResidualTransform(kernel_size=kernel_size, keys=("input",)).apply_transform(subj)  # ty: ignore[invalid-argument-type]
    return subj








def test_rejects_even_kernel() -> None:
    with pytest.raises(ValueError, match="odd"):
        PhaseResidualTransform(kernel_size=4)


# --- registry wiring (D9) ---------------------------------------------------


def test_phase_residual_is_registered_under_its_config_name() -> None:
    """The transform must be reachable from ``data.processing.transforms``.

    Before the registry it existed on disk with no way to be constructed from
    any config, so the consumer chain that reads its output was dead at link 0.
    """
    from spectramr.data.chain.registry import get_transform

    entry = get_transform("phase_residual")
    from spectramr.data.plane import project as plane_project

    assert entry.cls is plane_project.PhaseResidualTransform
    assert "phase_residual" in entry.produces

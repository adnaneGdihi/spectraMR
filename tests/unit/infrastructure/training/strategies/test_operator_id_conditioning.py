"""The (contrast, field) coordinate of an operator-identification batch."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.operator_id_conditioning import (
    resolve_conditioning,
)

pytestmark = pytest.mark.unit


def _cfg(conditioned: bool, num_contrasts: int = 3) -> SimpleNamespace:
    return SimpleNamespace(contrast_field_conditioning=conditioned, num_contrasts=num_contrasts)


def test_unconditioned_is_one_constant_coordinate() -> None:
    contrast, field = resolve_conditioning(_cfg(False), 2, torch.device("cpu"))
    assert contrast.tolist() == [0, 0]
    assert torch.allclose(field, torch.full((2,), math.log10(0.3)))


def test_conditioned_reads_the_batch_and_derives_the_field_coordinate() -> None:
    batch = {"contrast_idx": torch.tensor([1, 2]), "field_strength_t": torch.tensor([3.0, 1.5])}
    contrast, field = resolve_conditioning(_cfg(True), 2, torch.device("cpu"), batch)
    assert contrast.tolist() == [1, 2]
    assert torch.allclose(field, torch.log10(torch.tensor([3.0, 1.5])))


def test_conditioned_without_the_fields_raises() -> None:
    with pytest.raises(ValueError, match="contrast_idx and field_coord"):
        resolve_conditioning(_cfg(True), 2, torch.device("cpu"), {})

"""``working`` and ``complex_working``: the compute precision a chain stage runs in."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.stage_common.volume_ops import complex_working, working

pytestmark = pytest.mark.unit


def test_working_keeps_the_given_real_precision() -> None:
    assert working(torch.zeros(2, dtype=torch.float64), "op").dtype == torch.float64
    assert working(torch.zeros(2, dtype=torch.int16), "op").dtype == torch.float32


def test_working_refuses_complex_and_held_precision() -> None:
    with pytest.raises(TypeError, match="real data"):
        working(torch.zeros(2, dtype=torch.complex64), "op")
    with pytest.raises(TypeError, match="held precision"):
        working(torch.zeros(2, dtype=torch.float16), "op")


def test_complex_working_follows_the_real_precision() -> None:
    assert complex_working(torch.zeros(2, dtype=torch.float64), "op").dtype == torch.complex128
    assert complex_working(torch.zeros(2), "op").dtype == torch.complex64
    z = torch.zeros(2, dtype=torch.complex64)
    assert complex_working(z, "op") is z

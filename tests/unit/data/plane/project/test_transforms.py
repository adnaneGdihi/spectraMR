"""``NormalizeTransform`` refusals on the plane. Values (every dtype and (mean, std) pair, and a
strided input) are pinned by ``project+[normalize_transform]`` in ``_golden_det.py``."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P


@pytest.mark.parametrize(
    "x", [torch.ones(2, dtype=torch.float16), torch.ones(2, dtype=torch.complex64)]
)
def test_unserved_dtypes_raise_with_their_name(x):
    with pytest.raises(TypeError, match=str(x.dtype)):
        P.NormalizeTransform(0.0, 1.0)(x)


def test_autograd_input_is_refused():
    with pytest.raises(ValueError, match="requires_grad"):
        P.NormalizeTransform(0.0, 1.0)(torch.ones(2, requires_grad=True))

"""D24 ``partial_fourier`` runs on spectramr_io: axis option, output domain and refusals.

Against the retired torch kernel it agreed to a relative max of 1e-6 (``ky`` and ``kx``, real and
complex input), taken before the torch body was deleted (W3-8b).
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.native_call import native_axis_of
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degrade_seam import (
    UnsupportedDegradationError,
    degrade_provenance,
)
from spectramr.infrastructure.physics.fft_ops import fft2c

AXIS = "partial_fourier"


def _x() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(2, 4, 48, 40, generator=g, dtype=torch.complex64)


def test_the_registry_resolves_the_tagged_kernel_and_fires():
    assert native_axis_of(DEGRADATION_REGISTRY[AXIS].fn) == AXIS
    apply_degradation(AXIS, _x(), 0.6, seed=0)
    assert degrade_provenance()[f"physics_registry/{AXIS}"]["backend"] == "cpu"


@pytest.mark.parametrize(("option", "dim", "n"), [("ky", -2, 48), ("kx", -1, 40)])
def test_axis_selects_the_truncated_dimension(option, dim, n):
    k = fft2c(apply_degradation(AXIS, _x(), 1.0, seed=0, axis=option))
    empty = (k.abs().amax(dim=(0, 1, -1 if dim == -2 else -2)) < 1e-4).nonzero().flatten()
    assert empty.tolist() == list(range(n - round(n * 0.375), n))


def test_a_real_input_comes_back_complex_and_theta_zero_is_the_identity():
    x = _x()
    assert apply_degradation(AXIS, x.real.contiguous(), 0.6, seed=1).dtype == torch.complex64
    torch.testing.assert_close(apply_degradation(AXIS, x, 0.0, seed=1), x, rtol=0, atol=0)


def test_unknown_axis_grad_and_double_precision_are_refused():
    with pytest.raises(ValueError, match="'ky' or 'kx'"):
        apply_degradation(AXIS, _x(), 0.6, seed=0, axis="kz")
    with pytest.raises(RuntimeError, match="requires grad"):
        apply_degradation(AXIS, _x().requires_grad_(), 0.6, seed=0)
    with pytest.raises(UnsupportedDegradationError, match=AXIS):
        apply_degradation(AXIS, _x().to(torch.complex128), 0.6, seed=0)

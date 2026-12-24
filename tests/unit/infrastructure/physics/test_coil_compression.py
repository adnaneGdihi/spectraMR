"""``fit_svd_bases`` / ``apply_svd_bases`` against a direct torch SVD."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.coil_compression import apply_svd_bases, fit_svd_bases


def test_batched_bases_match_the_per_slice_fit() -> None:
    gen = torch.Generator().manual_seed(21)
    k = torch.complex(torch.randn(3, 6, 10, 14, generator=gen), torch.randn(3, 6, 10, 14, generator=gen))
    bases = fit_svd_bases(k, 2)
    assert bases.shape == (3, 6, 2)
    for s in range(3):
        u = torch.linalg.svd(k[s].reshape(6, -1), full_matrices=False)[0][:, :2]
        torch.testing.assert_close(bases[s].abs(), u.abs())


def test_batched_apply_matches_the_per_slice_apply_and_keeps_the_layout() -> None:
    gen = torch.Generator().manual_seed(22)
    k = torch.complex(torch.randn(2, 4, 8, 12, generator=gen), torch.randn(2, 4, 8, 12, generator=gen))
    bases = fit_svd_bases(k, 2)
    out = apply_svd_bases(k, bases)
    assert out.shape == (2, 2, 8, 12) and out.is_complex()
    for s in range(2):
        expected = torch.einsum("ck,chw->khw", bases[s].conj(), k[s])
        torch.testing.assert_close(out[s], expected)
    real = torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(2, 8, 8, 12)
    out_real = apply_svd_bases(real, bases)
    assert out_real.shape == (2, 4, 8, 12)
    torch.testing.assert_close(torch.complex(out_real[:, 0::2], out_real[:, 1::2]), out)


def test_batched_apply_refuses_a_mismatched_basis() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        apply_svd_bases(torch.zeros(2, 4, 8, 12, dtype=torch.complex64), torch.zeros(3, 4, 2))


def test_an_unknown_solver_raises() -> None:
    with pytest.raises(ValueError, match="basis solver"):
        fit_svd_bases(torch.zeros(1, 4, 8, 8, dtype=torch.complex64), 2, solver="qr")

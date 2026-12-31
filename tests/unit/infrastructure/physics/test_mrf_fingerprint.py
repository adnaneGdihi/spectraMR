"""Voxelwise IR-FISP fingerprints and the two-dimensional (T1, T2) dictionary."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.acquisition.mrf_crlb import ir_fisp_signal_and_jacobian
from spectramr.infrastructure.physics.mrf_fingerprint import (
    T1_LOG,
    T2_LOG,
    TE_MS,
    TR_MS,
    flip_schedule,
    invert_mrf,
    ir_fisp_fingerprint,
    mrf_dictionary,
    physical_t2,
)


def _ms(f: torch.Tensor, log_range: tuple[float, float]) -> torch.Tensor:
    return torch.exp(log_range[0] + (log_range[1] - log_range[0]) * f)


def _tissue(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    f = torch.rand(2, n, generator=torch.Generator().manual_seed(0))
    return f[0], physical_t2(f[0], f[1])


def test_signal_matches_the_jacobian_simulator_with_a_per_voxel_b1() -> None:
    f1, f2 = _tissue(8)
    flips = torch.tensor(flip_schedule(16))
    b1 = torch.linspace(0.8, 1.2, 8)
    ours = ir_fisp_fingerprint(f1, f2, 16, b1=b1)
    for i in range(8):
        pulse = torch.stack([flips * b1[i], torch.full((16,), TR_MS)], dim=1)
        ref, _ = ir_fisp_signal_and_jacobian(
            pulse, _ms(f1[i : i + 1], T1_LOG), _ms(f2[i : i + 1], T2_LOG), te_ms=TE_MS
        )
        assert torch.allclose(ours[i], ref[0], atol=1e-6)


def test_dictionary_spans_the_plane_and_separates_t2_at_one_t1() -> None:
    atoms, params = mrf_dictionary(16, 500)
    assert atoms.shape[0] == params.shape[0] <= 500
    assert abs(torch.corrcoef(params.T)[0, 1]) < 0.5  # the coupled diagonal gave 1.0
    same_t1 = params[:, 0] == params[-1, 0]
    unit = torch.nn.functional.normalize(atoms[same_t1], dim=1)
    # Distinct after normalisation, which a common exp(-TE/T2) factor would not be.
    assert (unit[0] - unit[-1]).norm() > 1e-2


def test_matching_recovers_t1_and_t2_independently() -> None:
    f1, f2 = _tissue(256)
    stack = 3.0 * ir_fisp_fingerprint(f1, f2, 16).T.reshape(1, 16, 16, 16)
    out = invert_mrf(stack, dict_size=500)[0].reshape(2, -1)
    assert (out[0] - f1).abs().mean() < 0.03
    assert (out[1] - f2).abs().mean() < 0.03


def test_a_dictionary_too_small_for_a_grid_is_refused() -> None:
    with pytest.raises(ValueError, match="dict_size"):
        mrf_dictionary(16, 3)

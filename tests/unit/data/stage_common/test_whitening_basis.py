"""``_Basis``: the condition number comes from spectramr_io's ``linalg:eigh``."""

from __future__ import annotations

import torch

from spectramr.data.stage_common.whitening_basis import _Basis
from tests.unit.infrastructure.physics._sio_spy import spy_ops


def _cov(c: int) -> torch.Tensor:
    a = torch.randn(c, c, dtype=torch.complex64, generator=torch.Generator().manual_seed(c))
    return a @ a.conj().T + torch.eye(c, dtype=torch.complex64)


def test_condition_runs_the_op_and_equals_torch_eigvalsh(monkeypatch):
    cov = _cov(5)
    seen = spy_ops(monkeypatch)
    basis = _Basis(cov)
    assert seen == [("linalg:eigh", "cpu")] * 2  # zca_whitener, then the condition number
    evals = torch.linalg.eigvalsh(cov.to(torch.complex128))
    assert abs(basis.condition - float(evals[-1] / evals[0])) <= 1e-12 * basis.condition


def test_a_kept_block_is_embedded_with_zero_rows_and_columns():
    keep = torch.tensor([True, False, True, True, False])
    basis = _Basis(_cov(5), keep)
    assert basis.kept == 3
    assert basis.whiten[1].abs().sum() == 0 and basis.whiten[:, 4].abs().sum() == 0
    eye = basis.noise_covariance(torch.complex64)
    assert torch.equal(eye.diagonal().real, keep.to(torch.float32))

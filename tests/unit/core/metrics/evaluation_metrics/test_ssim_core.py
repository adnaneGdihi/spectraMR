"""The SSIM codomain guard: synchronous, and deferred to one host check by the computer."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.evaluation_metrics.ssim_core import (
    _guard_ssim_codomain,
    check_codomain,
    deferred_codomain_checks,
)


@pytest.mark.parametrize("raw", [0.5, -1.0, 1.0 + 5e-6, -1.0 - 5e-6])
def test_deferred_guard_returns_what_the_synchronous_one_does(raw: float) -> None:
    value = torch.tensor(raw)
    expected = _guard_ssim_codomain(value, metric_name="ssim")
    with deferred_codomain_checks() as pending:
        got = _guard_ssim_codomain(value, metric_name="ssim")
    assert torch.equal(got, expected)
    assert len(pending) == 1 and pending[0][1] == "ssim"
    check_codomain(float(pending[0][0]), metric_name="ssim")


@pytest.mark.parametrize("raw", [1.5, -3.0, float("nan"), float("inf")])
def test_out_of_codomain_raises_sync_and_on_the_deferred_check(raw: float) -> None:
    with pytest.raises(ValueError, match="outside its codomain"):
        _guard_ssim_codomain(torch.tensor(raw), metric_name="ssim")
    with deferred_codomain_checks() as pending:
        _guard_ssim_codomain(torch.tensor(raw), metric_name="ssim")
    with pytest.raises(ValueError, match="outside its codomain"):
        check_codomain(float(pending[0][0]), metric_name="ssim")


def test_scope_is_reset_after_an_exception() -> None:
    with pytest.raises(RuntimeError), deferred_codomain_checks():
        raise RuntimeError
    with pytest.raises(ValueError):
        _guard_ssim_codomain(torch.tensor(2.0), metric_name="ssim")

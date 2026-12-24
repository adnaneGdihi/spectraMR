"""The ULF operator's non-Cartesian stage takes its NUFFT from the shared dispatch."""

from __future__ import annotations

import sys

import pytest
from tests.utils.tkbn_oracle import tkbn_backend  # noqa: F401
import torch

from spectramr.infrastructure.physics import ulf_forward_operator as ulf
from tests.utils.tkbn_oracle import require_tkbn

pytestmark = pytest.mark.usefixtures("tkbn_backend")


HW = (16, 16)


def _op(backend: str = "torchkbnufft") -> ulf.DifferentiableULFForwardOperator:
    return ulf.DifferentiableULFForwardOperator(
        image_shape=HW, enable_noise=False, enable_emi=False, nufft_backend=backend
    )


def _inputs():
    g = torch.Generator().manual_seed(8)
    rho = torch.rand(2, 1, *HW, generator=g)
    t1 = torch.full((2, 1, *HW), 1350.0)
    t2 = torch.full((2, 1, *HW), 110.0)
    b0 = torch.randn(2, 1, *HW, generator=g) * 20.0
    traj = (torch.rand(2, 150, generator=g) * 2 - 1) * torch.pi
    return rho, t1, t2, b0, traj


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.differential
def test_each_bin_is_the_old_batch_expanded_torchkbnufft_call(monkeypatch) -> None:
    tkbn = require_tkbn()
    old = tkbn.KbNufft(im_size=HW)
    real, worst = ulf.nufft_dispatch.forward, []

    def spy(backend, image, traj, **kw):
        out = real(backend, image, traj, **kw)
        ref = old(image, traj.unsqueeze(0).expand(image.shape[0], -1, -1))
        worst.append((backend, tuple(traj.shape), _rel(out, ref)))
        return out

    monkeypatch.setattr(ulf.nufft_dispatch, "forward", spy)
    rho, t1, t2, b0, traj = _inputs()
    _op()(rho, t1, t2, b0_map=b0, trajectory=traj)
    assert len(worst) == 6 and {(b, s) for b, s, _ in worst} == {("torchkbnufft", (2, 150))}
    assert max(e for *_, e in worst) < 1e-5


@pytest.mark.differential
def test_native_agrees_with_the_transition_backend() -> None:
    pytest.importorskip("spectramr_io")
    require_tkbn()
    rho, t1, t2, b0, traj = _inputs()
    ref = _op()(rho, t1, t2, b0_map=b0, trajectory=traj)
    got = _op("native")(rho, t1, t2, b0_map=b0, trajectory=traj)
    assert got.shape == (2, 1, 150) and _rel(got, ref) < 2e-3


def test_cartesian_needs_no_nufft_backend_package(monkeypatch) -> None:
    rho, t1, t2, b0, traj = _inputs()
    assert _op("native")(rho, t1, t2).shape == (2, 1, *HW)


def test_an_unknown_backend_raises_and_old_checkpoints_load() -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        _op("auto")
    op = _op()
    state = op.state_dict()
    state["_nufft_ob.table_0"] = torch.zeros(3)
    state["_nufft_ob.im_size"] = torch.tensor(HW)
    op.load_state_dict(state, strict=True)

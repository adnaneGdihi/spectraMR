"""``NUFFTForwardModel`` and the non-Cartesian DC layer take their NUFFT from the shared dispatch."""

from __future__ import annotations

import sys

import pytest
from tests.utils.tkbn_oracle import tkbn_backend  # noqa: F401
import torch

from spectramr.infrastructure.physics.nufft import dispatch
from spectramr.infrastructure.physics.nufft_data_consistency import NonCartesianDataConsistency
from spectramr.infrastructure.physics.nufft_ops import NUFFTForwardModel
from tests.utils.tkbn_oracle import needs_tkbn, require_tkbn

pytestmark = pytest.mark.usefixtures("tkbn_backend")


HW = (16, 12)
M = 220


def _case(seed: int = 2):
    g = torch.Generator().manual_seed(seed)
    traj = (torch.rand(2, M, generator=g) * 2 - 1) * torch.pi
    x = torch.complex(torch.randn(3, 1, *HW, generator=g), torch.randn(3, 1, *HW, generator=g))
    y = torch.complex(torch.randn(3, 1, M, generator=g), torch.randn(3, 1, M, generator=g))
    return traj, x, y


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.differential
def test_the_transition_model_is_the_old_torchkbnufft_pair() -> None:
    tkbn = require_tkbn()
    traj, x, y = _case()
    grid = tuple(int(s * 2.0) for s in HW)
    fwd = tkbn.KbNufft(im_size=HW, grid_size=grid, numpoints=6)
    adj = tkbn.KbNufftAdjoint(im_size=HW, grid_size=grid, numpoints=6)
    bt = traj.unsqueeze(0).expand(3, -1, -1)
    model = NUFFTForwardModel(im_size=HW, nufft_backend="torchkbnufft")
    assert _rel(model.forward_project(x, traj), fwd(x, bt)) < 1e-5
    assert _rel(model.adjoint_project(y, traj), adj(y, bt)) < 1e-5
    assert _rel(model(x, bt), fwd(x, bt)) < 1e-5


@pytest.mark.differential
def test_native_agrees_with_the_transition_model() -> None:
    pytest.importorskip("spectramr_io")
    require_tkbn()
    traj, x, y = _case()
    ref, got = NUFFTForwardModel(im_size=HW), NUFFTForwardModel(im_size=HW, nufft_backend="native")
    assert _rel(got.forward_project(x, traj), ref.forward_project(x, traj)) < 2e-3
    assert _rel(got.adjoint_project(y, traj), ref.adjoint_project(y, traj)) < 2e-3


@pytest.mark.parametrize("kw", [{"grid_size_factor": 1.25}, {"numpoints": 4}])
def test_a_kernel_no_backend_runs_raises(kw: dict) -> None:
    with pytest.raises(ValueError, match="2x grid and 6-point kernel"):
        NUFFTForwardModel(im_size=HW, **kw)
    if "grid_size_factor" in kw:
        with pytest.raises(ValueError, match="2x grid and 6-point kernel"):
            NonCartesianDataConsistency(im_size=HW, **kw)


@needs_tkbn
def test_backend_refusals_and_old_checkpoints(monkeypatch) -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        NUFFTForwardModel(im_size=HW, nufft_backend="auto")
    model = NUFFTForwardModel(im_size=HW)
    state = model.state_dict()
    state["nufft_forward.table_0"] = torch.zeros(3)
    state["nufft_adjoint.im_size"] = torch.tensor(HW)
    model.load_state_dict(state, strict=True)
    dc = NonCartesianDataConsistency(im_size=HW)
    state = dc.state_dict()
    state["operator.nufft_adjoint.table_0"] = torch.zeros(3)
    dc.load_state_dict(state, strict=True)


@pytest.mark.differential
@pytest.mark.parametrize("mode", ["gradient", "project"])
def test_the_dc_layer_runs_on_its_backend(mode: str) -> None:
    pytest.importorskip("spectramr_io")
    require_tkbn()
    traj, x, y = _case()
    w = torch.ones(1, 1, M)
    out = {
        be: NonCartesianDataConsistency(im_size=HW, mode=mode, learn_step=False, nufft_backend=be)(
            x, y, traj, dcf=w
        )
        for be in (dispatch.TRANSITION, "native")
    }
    assert _rel(out["native"], out[dispatch.TRANSITION]) < 5e-3


def test_the_cache_identity_names_the_backend() -> None:
    assert dispatch.kernel_identity("native")["nufft"]["backend"] == "native"
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        dispatch.kernel_identity("auto")

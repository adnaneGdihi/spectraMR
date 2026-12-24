"""PILOT samples on its learned trajectory through the NUFFT the run chose (``data.nufft_backend``)."""

from __future__ import annotations

import sys
import types

import pytest
from tests.utils.tkbn_oracle import tkbn_backend  # noqa: F401
import torch

from spectramr.infrastructure.physics.nufft import dispatch
from spectramr.infrastructure.training.strategies.pilot_strategy import PILOTStrategy
from tests.utils.tkbn_oracle import require_tkbn

pytestmark = pytest.mark.usefixtures("tkbn_backend")


IM = 16


def _pilot(monkeypatch, backend: str) -> PILOTStrategy:
    """The real ``__init__`` body under a stub parent init that supplies only what it reads."""
    ns = types.SimpleNamespace
    config = ns(
        model=ns(model_kwargs={"num_shots": 4, "samples_per_shot": 32}),
        acquisition=ns(codesign=ns(enabled=True, feasibility_lambda=0.01, field_of_view_m=0.2)),
        data=ns(sampling=ns(patch_size=(IM, IM, 1)), nufft_backend=backend),
        undersampling=ns(adaptive=ns(mask_learning_rate=1e-4)),
    )

    def _stub_parent_init(self, *a, **k):
        self.config, self.device, self.env = config, torch.device("cpu"), ns(opt_g=None)
        self._owned_modules, self._owned_wrappers = {}, {}

    monkeypatch.setattr(PILOTStrategy.__mro__[1], "__init__", _stub_parent_init, raising=False)
    return PILOTStrategy()


def _batch() -> torch.Tensor:
    return torch.randn(2, 2, IM, IM, generator=torch.Generator().manual_seed(4))


def test_the_sampled_input_runs_on_the_run_backend(monkeypatch) -> None:
    pytest.importorskip("spectramr_io")
    seen: list[str] = []
    for name in ("forward", "adjoint"):
        real = getattr(dispatch, name)
        monkeypatch.setattr(
            dispatch, name, lambda be, *a, _r=real, **k: (seen.append(be), _r(be, *a, **k))[1]
        )
    s = _pilot(monkeypatch, "native")
    out = s._sampled_input(_batch())
    assert out.shape == (2, 2, IM, IM) and torch.isfinite(out).all()
    assert seen and set(seen) == {"native"}
    out.abs().sum().backward()
    assert s._trajectory.grad is not None and s._trajectory.grad.abs().sum() > 0


@pytest.mark.differential
def test_the_transition_backend_is_the_old_torchkbnufft_pair(monkeypatch) -> None:
    tkbn = require_tkbn()
    s = _pilot(monkeypatch, "torchkbnufft")
    got = s._sampled_input(_batch()).detach()
    fwd, adj = tkbn.KbNufft(im_size=(IM, IM)), tkbn.KbNufftAdjoint(im_size=(IM, IM))
    s._nufft = types.SimpleNamespace(forward_at=fwd, adjoint_at=adj)
    ref = s._sampled_input(_batch()).detach()
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5


@pytest.mark.differential
def test_native_agrees_with_the_transition_backend(monkeypatch) -> None:
    pytest.importorskip("spectramr_io")
    require_tkbn()
    ref = _pilot(monkeypatch, "torchkbnufft")._sampled_input(_batch()).detach()
    got = _pilot(monkeypatch, "native")._sampled_input(_batch()).detach()
    assert float((got - ref).abs().max() / ref.abs().max()) < 5e-3


def test_refusals(monkeypatch) -> None:
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        _pilot(monkeypatch, "auto")

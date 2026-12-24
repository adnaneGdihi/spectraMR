"""PILOT keeps its learned trajectory inside the k-space edge the NUFFT accepts."""

from __future__ import annotations

import types

import pytest
import torch

from spectramr.infrastructure.training.optimizers.lookahead import Lookahead
from spectramr.infrastructure.training.strategies.pilot_strategy import PILOTStrategy


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def _pilot(monkeypatch, *, lr: float = 0.2, optimizer=torch.optim.SGD) -> PILOTStrategy:
    """The real ``__init__`` over a stubbed parent, with a real SGD as ``env.opt_g``."""
    other = torch.nn.Parameter(torch.zeros(1))
    opt = optimizer([other], lr=lr)
    config = _ns(
        model=_ns(model_kwargs={"num_shots": 2, "samples_per_shot": 8}),
        acquisition=_ns(codesign=_ns(enabled=True, field_of_view_m=0.2)),
        data=_ns(sampling=_ns(patch_size=(8, 8, 1)), nufft_backend="native"),
        undersampling=_ns(adaptive=_ns(mask_learning_rate=lr)),
    )

    def _parent_init(self, *a, **k):
        self.config, self.device = config, torch.device("cpu")
        self.env = _ns(opt_g=opt)
        self._owned_modules, self._owned_wrappers = {}, {}

    monkeypatch.setattr(PILOTStrategy.__mro__[1], "__init__", _parent_init)
    return PILOTStrategy()


def _step(s: PILOTStrategy, grad: torch.Tensor, scaler=None) -> None:
    """One optimizer step on the sampled-input loss plus a linear term with gradient ``grad``."""
    opt = s.env.opt_g
    opt.zero_grad(set_to_none=True)
    image = torch.ones(1, 2, 8, 8)
    loss = 0.0 * s._sampled_input(image).sum() + (s._trajectory * grad).sum()
    if scaler is None:
        loss.backward()
        opt.step()
    else:
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()


@pytest.mark.parametrize("amp", [False, True])
def test_a_step_that_leaves_the_range_trains_on_and_stays_inside(monkeypatch, amp):
    s = _pilot(monkeypatch)
    scaler = torch.amp.GradScaler("cpu") if amp else None
    with torch.no_grad():
        s._trajectory[0] = torch.tensor([0.49, -0.49])
    grad = torch.zeros_like(s._trajectory)
    grad[0] = torch.tensor([-1.0, 1.0])  # descent pushes the point outwards
    before = s._trajectory.detach().clone()

    _step(s, grad, scaler)
    _step(s, grad, scaler)  # the NUFFT refuses an outside point here

    assert s._trajectory[0].tolist() == [0.5, -0.5]
    torch.testing.assert_close(s._trajectory[1:], before[1:], rtol=0, atol=0)


def _restore(s: PILOTStrategy, saved: torch.Tensor) -> None:
    s._check_loss_states = lambda state: None
    s._materialize_owned_state = lambda state: None
    s.load_strategy_state_dict({"params": {"_trajectory": saved}})


def test_a_restored_outside_point_is_projected_and_can_move_inwards(monkeypatch):
    s = _pilot(monkeypatch)
    saved = s._trajectory.detach().clone()
    saved[0] = torch.tensor([0.7, -0.9])

    _restore(s, saved)

    assert s._trajectory[0].tolist() == [0.5, -0.5]
    torch.testing.assert_close(s._trajectory[1:], saved[1:], rtol=0, atol=0)
    grad = torch.zeros_like(saved)
    grad[0] = torch.tensor([0.5, -0.5])
    _step(s, grad)
    assert s._trajectory[0].tolist() == pytest.approx([0.4, -0.4])


class _ScheduleFree(torch.optim.SGD):
    """The mode API that marks a schedule-free optimizer."""

    def train(self) -> None: ...

    def eval(self) -> None: ...


@pytest.mark.parametrize("wrap", [False, True])
def test_a_schedule_free_optimizer_is_refused_by_name(monkeypatch, wrap):
    make = _ScheduleFree
    if wrap:

        def make(params, lr):
            return Lookahead(_ScheduleFree(params, lr=lr))

    with pytest.raises(ValueError, match="schedule-free optimizer _ScheduleFree"):
        _pilot(monkeypatch, optimizer=make)

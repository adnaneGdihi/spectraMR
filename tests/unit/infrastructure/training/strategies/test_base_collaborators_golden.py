"""Characterisation goldens for the collaborators 4e moves out of ``strategies/base.py``.

Gradient clipping, the owned-state round trip and the loss orchestration are exercised on
host stubs (``object.__new__``) whose overridden hooks are spied, so a collaborator that
captures the parent's function instead of dispatching through ``self`` leaves a counter at
zero. Regenerate with ``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.training.strategies import base as base_module
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from tests.fixtures.golden_compare import check_golden, golden_mismatch, tensor_digest


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def log_info(self, msg: str, **_: Any) -> None:
        self.lines.append(f"info: {msg}")

    def log_warning(self, msg: str, **_: Any) -> None:
        self.lines.append(f"warning: {msg}")


class _Strat(BaseTrainingStrategy):
    def _compute_losses_impl(self, *args, **kwargs):  # pragma: no cover - stub
        return {}


def _clip_host(enable_clip: bool, log_gradients: bool) -> _Strat:
    host = object.__new__(_Strat)
    host.config = SimpleNamespace(
        optimization=SimpleNamespace(
            gradient=SimpleNamespace(clip=SimpleNamespace(value=2.0, enabled=enable_clip))
        ),
        logging=SimpleNamespace(log_gradients=log_gradients, intervals=SimpleNamespace(log=7)),
    )
    host.env = SimpleNamespace(model_type="golden")
    host.logging_service = _Log()
    return host


def _grad_model(fill: float) -> nn.Linear:
    model = nn.Linear(2, 2)
    model.weight.grad = torch.full_like(model.weight, fill)
    model.bias.grad = torch.full_like(model.bias, fill)
    return model


def _clipping_record() -> dict[str, Any]:
    record: dict[str, Any] = {}
    steps = {"neither": 3, "log": 7, "anomaly": 100, "both": 700}
    for enable, (when, step), fill in itertools.product((True, False), steps.items(), (0.5, 600.0)):
        host = _clip_host(enable, log_gradients=True)
        model = _grad_model(fill)
        norm = host._clip_and_log_gradients(model, epoch=2, step=step, model_name="m")
        record[f"clip={enable} {when} grad={fill}"] = {
            "returned": norm,
            "grad": tensor_digest(torch.cat([p.grad.flatten() for p in model.parameters()])),
            "log": host.logging_service.lines,
        }
    return record


def test_gradient_clipping_matches_the_golden() -> None:
    check_golden("strategies/base_gradient_clipping.json", _clipping_record())


def test_gradient_clipping_dispatches_through_self(monkeypatch) -> None:
    calls: list[str] = []
    original = _Strat._compute_gradient_norm

    def spy(self, model, enable_clip, clip_value):
        calls.append("norm")
        return original(self, model, enable_clip, clip_value)

    monkeypatch.setattr(_Strat, "_compute_gradient_norm", spy)
    monkeypatch.setattr(
        _Strat,
        "_check_and_log_gradient_anomalies",
        lambda self, **kw: calls.append("anomalies"),
        raising=False,
    )
    _clip_host(True, True)._clip_and_log_gradients(_grad_model(1.0), epoch=0, step=7)
    assert calls == ["norm", "anomalies"]


def test_the_clipping_golden_goes_red_on_a_changed_threshold(monkeypatch) -> None:
    """Rule 15: a different clip value and a dropped log line are both caught."""
    monkeypatch.setattr(
        BaseTrainingStrategy, "_get_gradient_clipping_config", lambda self: (3.0, True)
    )
    assert golden_mismatch("strategies/base_gradient_clipping.json", _clipping_record())
    monkeypatch.undo()
    monkeypatch.setattr(
        BaseTrainingStrategy, "_check_and_log_gradient_anomalies", lambda self, **kw: None
    )
    assert golden_mismatch("strategies/base_gradient_clipping.json", _clipping_record())


# --- owned state round trip -------------------------------------------------------------


class _StatefulLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("ring", torch.zeros(3))

    def loss_state_dict(self) -> dict[str, Any]:
        return {"ring": self.ring.clone()}

    def load_loss_state_dict(self, state: dict[str, Any]) -> None:
        self.ring.copy_(state["ring"])


class _Owner(BaseTrainingStrategy):
    checkpointed_counters = ("steps_seen",)
    materialized = 0

    def _compute_losses_impl(self, *args, **kwargs):  # pragma: no cover - stub
        return {}

    def _materialize_owned_state(self, state):
        type(self).materialized += 1


def _owner(seed: int) -> _Owner:
    torch.manual_seed(seed)
    host = object.__new__(_Owner)
    host.env = SimpleNamespace(
        generator=nn.Linear(2, 2), discriminator=None, losses={"ring": _StatefulLoss()}
    )
    host.head = nn.Linear(3, 3)
    host.tail = nn.Linear(2, 1)
    host.scale = nn.Parameter(torch.tensor(1.5))
    host.steps_seen = 4
    return host


def _state_record() -> dict[str, Any]:
    _Owner.materialized = 0
    src = _owner(0)
    src.env.losses["ring"].ring.add_(torch.tensor([1.0, 2.0, 3.0]))
    state = src.strategy_state_dict()
    dst = _owner(1)
    dst.steps_seen = 0
    dst.check_strategy_state(state)
    dst.load_strategy_state_dict(state)
    refusal = None
    try:
        _owner(2).check_strategy_state({"losses": {}})
    except RuntimeError as err:
        refusal = str(err)
    return {
        "keys": sorted(state),
        "modules": sorted(state["modules"]),
        "params": sorted(state["params"]),
        "counters": state["counters"],
        "state_digest": {
            f"{kind}.{k}.{n}": tensor_digest(t)
            for kind in ("modules", "params")
            for k, v in state[kind].items()
            for n, t in (v.items() if isinstance(v, dict) else [("", v)])
        },
        "restored_head_equal": all(
            torch.equal(a, b)
            for a, b in zip(src.head.parameters(), dst.head.parameters(), strict=True)
        ),
        "restored_scale": float(dst.scale.detach()),
        "restored_counter": dst.steps_seen,
        "restored_ring": tensor_digest(dst.env.losses["ring"].ring),
        "materialize_calls": _Owner.materialized,
        "refusal": refusal,
    }


def test_owned_state_round_trip_matches_the_golden() -> None:
    check_golden("strategies/base_owned_state.json", _state_record())


def test_the_state_golden_goes_red_on_a_lost_entry(monkeypatch) -> None:
    monkeypatch.setattr(_Owner, "checkpointed_counters", ())
    assert golden_mismatch("strategies/base_owned_state.json", _state_record())


# --- loss orchestration ------------------------------------------------------------------


def _losses_host(impl_keys: tuple[str, ...], declared: dict[str, float]) -> _Strat:
    class _Impl(BaseTrainingStrategy):
        def _compute_losses_impl(self, input_batch, target_batch, epoch, **kwargs):
            self.impl_calls += 1
            return {k: torch.tensor(float(i + 1)) for i, k in enumerate(impl_keys)}

    host = object.__new__(_Impl)
    host.impl_calls = 0
    host.amp_helper = SimpleNamespace(
        get_autocast_context=lambda: torch.autocast("cpu", enabled=False)
    )
    host.logging_service = _Log()
    host.config = SimpleNamespace(
        losses=SimpleNamespace(
            reconstruction=SimpleNamespace(
                warmup_iterations=10, **{f"lambda_{k}": v for k, v in declared.items()}
            )
        )
    )
    host.loop_state = SimpleNamespace(iteration=0, loss_weight_overrides=None)
    return host


def _loss_orchestration_record() -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in ("g_total_loss", "g_loss_total", "loss_total", "total"):
        host = _losses_host((key, "l1"), {"l1": 1.0})
        losses, metrics = host._compute_losses(torch.zeros(1), torch.zeros(1), 0, batch={"x": 1})
        record[f"synonym {key}"] = {
            "keys": sorted(losses),
            "total": float(losses["g_total_loss"]),
            "metrics": sorted(metrics),
            "impl_calls": host.impl_calls,
        }
    host = _losses_host(("l1",), {"l1": 1.0})
    try:
        host._compute_losses(torch.zeros(1), torch.zeros(1), 0)
    except ValueError as err:
        record["missing total"] = str(err)
    host = _losses_host(("g_total_loss",), {"l1": 1.0, "l2": 0.5})
    first, _ = host._compute_losses(torch.zeros(1), torch.zeros(1), 0)
    host._compute_losses(torch.zeros(1), torch.zeros(1), 0)
    record["zero fill"] = {
        "keys": sorted(first),
        "filled": {k: float(v) for k, v in first.items()},
        "warnings": host.logging_service.lines,
        "declared": sorted(host._declared_loss_keys),
        "gated": sorted(host._warmup_gated_loss_keys),
    }
    for iteration in (0, 5, 50):
        host = _losses_host(("g_total_loss",), {"l1": 1.0, "adversarial": 0.1})
        host.loop_state.iteration = iteration
        record[f"weights at {iteration}"] = {
            "get": {
                n: host._get_loss_weight(n, iteration=iteration) for n in ("l1", "adversarial")
            },
            "live": {n: host._live_loss_weight(n) for n in ("l1", "adversarial")},
            "declared": host._live_weight_is_declared("l1"),
            "undeclared": host._live_weight_is_declared("lpips"),
            "optional": host._optional_live_weight("lpips"),
            "static": host._live_or_static_weight("lpips", 0.3),
        }
    return record


def test_loss_orchestration_matches_the_golden() -> None:
    check_golden("strategies/base_loss_orchestration.json", _loss_orchestration_record())


def test_the_loss_golden_goes_red_on_a_dropped_synonym(monkeypatch) -> None:
    source = _loss_orchestration_record()
    assert not golden_mismatch("strategies/base_loss_orchestration.json", source)
    monkeypatch.setattr(
        BaseTrainingStrategy,
        "_ensure_declared_losses_present",
        lambda self, loss_dict, *, iteration: frozenset(),
    )
    assert golden_mismatch("strategies/base_loss_orchestration.json", _loss_orchestration_record())


# --- the Bend harness patches names looked up in base.py's globals -----------------------


def test_train_step_looks_apply_pre_model_up_in_the_base_module() -> None:
    """``validation_mirror_harness`` assigns ``base.apply_pre_model``; only a lookup here sees it."""
    assert "apply_pre_model" in BaseTrainingStrategy.train_step.__code__.co_names
    assert BaseTrainingStrategy.train_step.__globals__ is vars(base_module)

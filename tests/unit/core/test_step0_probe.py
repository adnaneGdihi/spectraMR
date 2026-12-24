"""The step-0 loss probe: inert unless armed, and restored even when the step raises."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.step0_probe import (
    LossTermSink,
    active_loss_sinks,
    armed,
    is_graph_connected,
    reached_models,
    report_weighted_terms,
)


def test_no_sink_is_active_by_default():
    assert active_loss_sinks() == ()


def test_arming_exposes_the_sink_and_disarming_restores_none():
    sink = LossTermSink()
    with armed(sink):
        assert active_loss_sinks() == (sink,)
    assert active_loss_sinks() == ()


def test_nested_arming_keeps_both_sinks_until_each_disarms():
    outer, inner = LossTermSink(), LossTermSink()
    with armed(outer):
        with armed(inner):
            assert active_loss_sinks() == (outer, inner)
        assert active_loss_sinks() == (outer,)
    assert active_loss_sinks() == ()


def test_a_raise_inside_the_armed_body_still_disarms():
    with pytest.raises(RuntimeError), armed(LossTermSink()):
        raise RuntimeError("step failed")
    assert active_loss_sinks() == ()


def test_report_weighted_terms_reaches_every_armed_sink_and_is_inert_unarmed():
    w = torch.ones(2, requires_grad=True)
    report_weighted_terms({"a": ((w * 2).sum(), 1.0)})  # unarmed: nothing to reach, no raise
    first, second = LossTermSink(), LossTermSink()
    with armed(first), armed(second):
        report_weighted_terms({"a": ((w * 2).sum(), 1.0), "b": ((w * 3).sum(), 0.0)})
    for sink in (first, second):
        assert [(o.name, o.weight, o.zero_cause) for o in sink.observations] == [
            ("a", 1.0, None),
            ("b", 0.0, "caller_supplied"),
        ]


def test_observe_term_appends_one_observation_per_call():
    sink = LossTermSink()
    w = torch.ones(2, requires_grad=True)
    sink.observe_term("l1", (w * 2).sum(), 1.0, grad_enabled=True, zero_cause=lambda: "x")
    sink.observe_term("l1", (w * 2).sum().detach(), 0.0, grad_enabled=True, zero_cause=lambda: "x")
    assert [(o.name, o.connected, o.zero_cause) for o in sink.observations] == [
        ("l1", True, None),
        ("l1", False, "x"),
    ]


def test_observe_term_never_raises_into_the_loss_path():
    sink = LossTermSink()

    def boom() -> str:
        raise KeyError("no table")

    sink.observe_term("l1", torch.zeros(()), 0.0, grad_enabled=True, zero_cause=boom)
    assert sink.observations == []
    assert "KeyError" in sink.error


def test_reached_models_follows_the_graph_to_parameters():
    gen, disc = torch.nn.Linear(4, 4), torch.nn.Linear(4, 1)
    owner = {id(p): "generator" for p in gen.parameters()}
    owner.update({id(p): "discriminator" for p in disc.parameters()})
    x = torch.randn(2, 4)
    assert reached_models(disc(gen(x)).mean(), owner) == {"generator", "discriminator"}
    assert reached_models(disc(gen(x).detach()).mean(), owner) == {"discriminator"}


def test_graph_connection_reads_requires_grad_and_grad_fn():
    w = torch.ones(2, requires_grad=True)
    assert is_graph_connected((w * 2).sum())
    assert not is_graph_connected((w * 2).sum().detach())
    assert not is_graph_connected(w)  # a leaf has no grad_fn
    assert not is_graph_connected(1.0)


def test_the_late_owner_is_resolved_once_at_the_first_term():
    w = torch.ones(2, requires_grad=True)
    calls = []

    def late():
        calls.append(1)
        return {id(w): "generator"}, ["note"]

    sink = LossTermSink(param_owner={}, late_owner=late)
    for _ in range(2):
        sink.observe_term("l1", (w * 2).sum(), 1.0, grad_enabled=True, zero_cause=lambda: "x")
    assert calls == [1] and sink.notes == ["note"]
    assert all(o.reaches == {"generator"} for o in sink.observations)


def test_a_shared_subgraph_is_walked_once():
    w = torch.ones(2, requires_grad=True)
    shared = w * 2
    loss = (shared + shared * 3).sum()
    assert reached_models(loss, {id(w): "generator"}) == {"generator"}


def test_reported_sum_drops_zero_weight_terms_from_report_and_sum_alike():
    from spectramr.core.step0_probe import reported_sum

    w = torch.ones(2, requires_grad=True)
    a, b = (w * 2).sum(), torch.zeros(())
    sink = LossTermSink()
    with armed(sink):
        total = reported_sum({"a": (a, 1.0), "b": (b, 0.0)})
    assert [o.name for o in sink.observations] == ["a"]
    assert torch.equal(total, a)
    assert reported_sum({"b": (b, 0.0)}) is None

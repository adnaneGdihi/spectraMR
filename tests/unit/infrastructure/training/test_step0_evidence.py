"""``step0_evidence``: output description, parameter ownership and loss-term verdicts.

Pure functions over metadata, tested directly. The FSDP2 test shards a stub with
``fully_shard`` on a one-rank CPU gloo group: autograd accumulates into each
``FSDPParam``'s unsharded parameter, which ``parameters()`` does not return.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from spectramr.core.step0_probe import LossTermObservation, LossTermSink, reached_models
from spectramr.infrastructure.training.step0_evidence import (
    describe_output,
    fsdp2_unsharded_owner,
    loss_terms,
    model_classes,
    param_owner,
)


class _Wrapper(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner


@dataclasses.dataclass
class _Out:
    sample: torch.Tensor
    mu: torch.Tensor


def _obs(name="t", *, connected=True, weight=1.0, grad=True, cause=None, reaches=("generator",)):
    return LossTermObservation(name, connected, weight, grad, cause, frozenset(reaches))


def _verdict(*observations, gen=True, reported=()):
    sink = LossTermSink(observations=list(observations))
    return loss_terms(sink, list(reported), gen)


class TestDescribeOutput:
    def test_complex_nested_and_dataclass_leaves(self):
        out = describe_output(
            (torch.zeros(1, 2, 8, 8, 8, dtype=torch.complex64), {"mu": torch.zeros(1)}),
            grad_enabled=False,
        )
        assert out["observed_domain"] == "complex" and out["spatial_rank"] == 3
        assert out["grad_enabled"] is False
        assert [t["path"] for t in out["tensors"]] == ["[0]", "[1]['mu']"]
        dc = describe_output(_Out(torch.zeros(1, 1, 4, 4), torch.zeros(1)), grad_enabled=True)
        assert [t["path"] for t in dc["tensors"]] == [".sample", ".mu"]

    def test_an_unrecognised_container_is_unverified(self):
        out = describe_output(object(), grad_enabled=True)
        assert out["status"] == "unverified" and out["unrecognised"] == ["output: builtins.object"]


class TestOwnership:
    def test_classes_and_parameters_are_read_through_the_wrapper(self):
        inner = nn.Linear(2, 2)
        models = {"generator": _Wrapper(inner)}
        assert model_classes(models)["generator"]["class"] == "torch.nn.modules.linear.Linear"
        assert set(param_owner(models)) == {id(p) for p in inner.parameters()}

    def test_a_module_without_fsdp_state_adds_nothing(self):
        assert fsdp2_unsharded_owner({"generator": nn.Linear(2, 2)}) == ({}, [])

    def test_an_unreadable_fsdp_state_is_noted_not_guessed(self):
        odd = nn.Linear(2, 2)
        odd._get_fsdp_state = lambda: SimpleNamespace()  # no _fsdp_param_group
        owner, notes = fsdp2_unsharded_owner({"generator": odd})
        assert owner == {} and notes == ["FSDP2: unsharded leaves not mapped"]

    def test_fsdp2_unsharded_leaves_reach_the_generator(self, tmp_path):
        if not dist.is_available() or dist.is_initialized():
            pytest.skip("needs a fresh torch.distributed")
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        store = dist.FileStore(str(tmp_path / "store"), 1)
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        try:
            model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
            mesh = init_device_mesh("cpu", (1,))
            for layer in model:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh)
            models = {"generator": model}
            sink = LossTermSink(
                param_owner=param_owner(models), late_owner=lambda: fsdp2_unsharded_owner(models)
            )
            loss = model(torch.randn(2, 4)).pow(2).mean()
            # Without the late map the sharded parameters are never the graph's leaves.
            assert reached_models(loss, param_owner(models)) == frozenset()
            sink.observe_term("l1", loss, 1.0, grad_enabled=True, zero_cause=lambda: "x")
            assert sink.error is None and sink.notes == []
            assert loss_terms(sink, [], True)["l1"]["status"] == "pass"
        finally:
            dist.destroy_process_group()


class TestVerdicts:
    def test_connected_weighted_and_reaching_the_generator_passes(self):
        assert _verdict(_obs())["t"]["status"] == "pass"

    def test_detached_or_statically_zero_fails(self):
        assert _verdict(_obs(connected=False))["t"]["status"] == "fail"
        assert _verdict(_obs(weight=0.0, cause="declared_zero"))["t"]["status"] == "fail"

    @pytest.mark.parametrize(
        "cause", ["warmup", "scheduled", "computer_schedule", "caller_supplied"]
    )
    def test_a_transient_zero_is_unverified(self, cause):
        assert _verdict(_obs(weight=0.0, cause=cause))["t"]["status"] == "unverified"

    def test_reach_decides_between_pass_and_unverified(self):
        assert _verdict(_obs(reaches=("discriminator",)))["t"]["status"] == "unverified"
        assert _verdict(_obs(), gen=False)["t"]["status"] == "unverified"
        sink = LossTermSink(
            observations=[_obs(reaches=())], notes=["FSDP2: unsharded leaves not mapped"]
        )
        reason = loss_terms(sink, [], True)["t"]["reason"]
        assert "FSDP2" in reason

    def test_only_grad_enabled_calls_count(self):
        terms = _verdict(_obs(), _obs(connected=False, grad=False), _obs("eval", grad=False))
        assert terms["t"]["status"] == "pass" and terms["eval"]["status"] == "unverified"

    def test_unprobed_reported_keys_are_listed_and_totals_dropped(self):
        terms = _verdict(reported=("g_adversarial", "g_total_loss", "x_nonfinite_substitutions"))
        assert set(terms) == {"g_adversarial"}
        assert terms["g_adversarial"]["status"] == "unverified"

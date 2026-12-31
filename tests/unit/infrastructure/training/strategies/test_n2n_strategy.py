"""Unit tests for :mod:`spectramr.infrastructure.training.strategies.n2n_strategy`.

The strategy runs the shared reconstruction step and owns only how the training
target is formed from the loader's repetition stack (``data.n2n_pairing``). The
tests pin that the target is never the input's own slot, that each pairing reads
the slots it names, and that a run without a stack refuses to start.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.enums import Task
from spectramr.infrastructure.training.strategies.n2n_strategy import (
    NoiseToNoiseStrategy,
    pair_from_stack,
)
from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionStepMixin

B, C, H, W = 4, 8, 16, 16


def _stack(n_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Slot s is filled with the value s, so a target names its slot exactly."""
    slots = torch.stack([torch.full((B, C, H, W, 1), float(s)) for s in range(n_slots)], dim=1)
    return slots[:, 0], slots.reshape(B, n_slots * C, H, W, 1)


def _bare(pairing: str | None, target_mode: str = "rep_pair", **data) -> NoiseToNoiseStrategy:
    strategy = NoiseToNoiseStrategy.__new__(NoiseToNoiseStrategy)
    strategy.config = SimpleNamespace(
        data=SimpleNamespace(n2n_pairing=pairing, target_mode=target_mode, **data)
    )
    strategy.logging_service = None
    return strategy


def _ready(pairing: str) -> NoiseToNoiseStrategy:
    strategy = _bare(pairing)
    strategy._setup_strategy_specific_components()
    return strategy


def test_ordered_takes_the_second_half():
    x, stack = _stack(2)
    assert torch.equal(pair_from_stack(x, stack, "ordered"), torch.ones_like(x))


def test_one_vs_rest_mean_averages_the_other_slots():
    x, stack = _stack(3)
    assert torch.equal(pair_from_stack(x, stack, "one_vs_rest_mean"), torch.full_like(x, 1.5))


def test_random_pair_draws_every_other_slot_and_never_the_input():
    x, stack = _stack(3)
    g = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(50):
        target = pair_from_stack(x, stack, "random_pair", generator=g)
        values = target.flatten(1)[:, 0]
        # Each sample's target is one whole slot, drawn per sample.
        assert torch.equal(target, values.view(B, 1, 1, 1, 1).expand_as(target))
        seen |= set(values.tolist())
    assert seen == {1.0, 2.0}


@pytest.mark.parametrize(
    ("n_slots", "pairing", "match"),
    [
        (1, "random_pair", "at least two"),
        (3, "ordered", "two halves"),
        (2, "bogus", "Unknown n2n pairing"),
    ],
)
def test_pairing_refuses_a_stack_it_cannot_pair(n_slots, pairing, match):
    x, stack = _stack(n_slots)
    with pytest.raises(ValueError, match=match):
        pair_from_stack(x, stack, pairing)


def test_a_stack_that_does_not_tile_the_input_raises():
    x, stack = _stack(2)
    with pytest.raises(ValueError, match="not a multiple"):
        pair_from_stack(x, stack[:, :-1], "ordered")


def test_strategy_composes_the_shared_step_and_declares_denoising():
    assert ReconstructionStepMixin in NoiseToNoiseStrategy.__mro__
    assert NoiseToNoiseStrategy.capabilities.tasks == frozenset({Task.DENOISING})


@pytest.mark.parametrize("pairing", [None, "rep_pair"])
def test_strategy_refuses_to_start_without_a_pairing(pairing):
    with pytest.raises(ValueError, match=r"data\.n2n_pairing"):
        _bare(pairing)._setup_strategy_specific_components()


def test_unpack_forms_the_target_from_the_stack():
    strategy = _bare("ordered")
    strategy._setup_strategy_specific_components()
    x, stack = _stack(2)
    inp, target = strategy._unpack_batch({"input": {"data": x}, "kspace_reps": {"data": stack}})
    assert inp is x
    assert torch.equal(target, torch.ones_like(x))


def test_a_split_target_is_split_here_from_a_one_slot_stack(monkeypatch):
    """r2r: the loader serves y alone; the strategy splits it and hides y from measured_kspace."""
    from spectramr.core.seeding import SeedPlan, active_plan, install_plan

    before = active_plan()
    install_plan(SeedPlan(master=3))
    try:
        r2r = {"r2r_alpha": 1.0, "r2r_covariance_source": "committed"}
        strategy = _bare("ordered", "r2r", **r2r)
        strategy._setup_strategy_specific_components()
        strategy.on_epoch_start(2)
        y = torch.randn(B, 8, H, W, 1)
        batch = {
            "input": {"data": y},
            "kspace_reps": {"data": y.clone()},
            "measured_kspace": {"data": y.clone()},
            "kspace_scale": torch.ones(B),
        }
        inp, target = strategy._unpack_batch(batch)
        assert strategy._split_pass == 2
        assert torch.allclose((inp + target) / 2, y, atol=1e-5)  # alpha = 1
        assert not torch.equal(inp, y)
        assert batch["measured_kspace"]["data"] is inp
        with pytest.raises(ValueError, match="one-slot stack"):
            strategy._unpack_batch({**batch, "kspace_reps": {"data": torch.cat([y, y], 1)}})
    finally:
        install_plan(before)


def test_unpack_without_a_stack_reads_the_served_target():
    """The validation split serves input/target, never a stack."""
    strategy = _bare("random_pair")
    strategy._setup_strategy_specific_components()
    x, y = torch.zeros(B, C, H, W), torch.ones(B, C, H, W)
    inp, target = strategy._unpack_batch({"input": {"data": x}, "target": {"data": y}})
    assert inp is x and target is y


def test_a_stack_without_an_input_tensor_is_refused():
    strategy = _bare("ordered")
    strategy._setup_strategy_specific_components()
    with pytest.raises(ValueError, match="no input tensor"):
        strategy._unpack_batch({"input": {"path": "x"}, "kspace_reps": {"data": _stack(2)[1]}})


def test_loop_batch_round_trips_the_stack_through_the_adapter():
    """The loop runs BatchAdapter.from_dict before the strategy sees the batch."""
    from spectramr.data.batch_types import BatchAdapter

    strategy = _bare("ordered")
    strategy._setup_strategy_specific_components()
    x, stack = _stack(2)
    batch = BatchAdapter.from_dict({"input": {"data": x}, "kspace_reps": {"data": stack}})
    assert batch.target is None
    inp, target = strategy._unpack_batch(batch)
    assert torch.equal(inp, x)
    assert torch.equal(target, torch.ones_like(x))


def test_kernel_source_targets_the_third_slot_and_reads_the_second():
    x, stack = _stack(3)
    assert torch.equal(pair_from_stack(x, stack, "kernel_source"), torch.full_like(x, 2.0))
    strategy = _ready("kernel_source")
    source = strategy._kernel_source({"kspace_reps": stack}, x)
    assert torch.equal(source, torch.ones_like(x))


def test_kernel_source_refuses_a_group_of_two():
    x, stack = _stack(2)
    with pytest.raises(ValueError, match="three repetitions"):
        pair_from_stack(x, stack, "kernel_source")


def test_kernel_source_at_validation_is_the_alternate_input_or_an_error():
    x = _stack(3)[0][..., 0]  # validation tensors arrive with depth folded into the batch
    strategy = _ready("kernel_source")
    assert torch.equal(strategy._kernel_source({"input_alt": x + 1.0}, x), x + 1.0)
    with pytest.raises(ValueError, match="no second repetition"):
        strategy._kernel_source({"input": x}, x)


def test_kernel_source_refuses_the_second_repetition_forward():
    x, _ = _stack(3)
    with pytest.raises(ValueError, match="rep_heldout_error"):
        _ready("kernel_source")._alternate_validation_context({}, x)
    assert _ready("random_pair")._alternate_validation_context({"k": 1}, x) == {"k": 1}


class _FakeHead(torch.nn.Module):
    mean_net = torch.nn.Identity()

    def direction_report(self, x, second, third):
        self.seen = (x, second, third)
        return {"val_rep_direction_captured": 1.0, "val_rep_direction_total": 2.0}


def _direction_strategy(generator: torch.nn.Module) -> NoiseToNoiseStrategy:
    strategy = _bare("direction_pair")
    strategy.env = SimpleNamespace(generator=generator)
    strategy.n2n_pairing = "direction_pair"
    strategy.config.model = SimpleNamespace(warm_start=None)
    return strategy


def test_direction_pair_targets_the_second_slot_and_needs_three():
    x, stack = _stack(3)
    assert torch.equal(pair_from_stack(x, stack, "direction_pair"), torch.ones_like(x))
    with pytest.raises(ValueError, match="three repetitions"):
        pair_from_stack(*_stack(2), "direction_pair")


def test_direction_metrics_read_the_heldout_repetition():
    x = _stack(3)[0][..., 0]
    second, third = x + 1.0, x + 5.0
    head = _FakeHead()
    metrics = _direction_strategy(head)._direction_metrics(
        x, {"input_alt": second, "heldout_a": third}
    )
    assert metrics == {"val_rep_direction_captured": 1.0, "val_rep_direction_total": 2.0}
    assert torch.equal(head.seen[1], second) and torch.equal(head.seen[2], third)
    with pytest.raises(ValueError, match="emit_heldout_repetitions"):
        _direction_strategy(head)._direction_metrics(x, {"input_alt": second})


def test_direction_pair_refuses_another_model_and_a_missing_mean():
    with pytest.raises(ValueError, match="posterior_direction_head"):
        _direction_strategy(torch.nn.Identity())._direction_head()
    with pytest.raises(ValueError, match=r"model\.warm_start\.mean_checkpoint"):
        _direction_strategy(_FakeHead())._load_frozen_mean()


def test_the_frozen_mean_is_loaded_from_the_warm_start_block_with_the_exact_policy(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "spectramr.infrastructure.training.strategies.n2n_strategy.weights",
        lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs),
    )
    head = _FakeHead()
    strategy = _direction_strategy(head)
    strategy.config.model = SimpleNamespace(
        warm_start=SimpleNamespace(
            vae_checkpoint_path=None,
            freeze_vae=True,
            backbone_checkpoint=None,
            mean_checkpoint="best.safetensors",
            model_fields_set={"mean_checkpoint"},
        )
    )
    strategy._load_frozen_mean()
    assert seen["args"] == ("best.safetensors", "generator", head.mean_net)
    assert seen["kwargs"] == {"policy": "exact"}


def _validation_context(monkeypatch, dc_layer):
    seen = {}
    parent = next(c for c in NoiseToNoiseStrategy.__mro__[1:] if "validation_step" in c.__dict__)
    monkeypatch.setattr(parent, "validation_step", lambda self, i, t, **kw: seen.update(kw) or {})
    strategy = _ready("kernel_source")
    strategy.dc_layer = dc_layer
    strategy.env = SimpleNamespace(
        generator=torch.nn.Identity(),
        config=SimpleNamespace(model=SimpleNamespace(input_type="image")),
    )
    x = torch.randn(2, 4, 8, 8)
    batch = {"input_alt": x + 1.0, "mask": torch.ones(2, 1, 8, 8), "measured_kspace": x}
    strategy.validation_step(x, x, batch_data=batch)
    return seen["batch_context"], x


def test_kernel_source_validation_applies_dc_when_the_generator_owns_a_layer(monkeypatch):
    context, x = _validation_context(monkeypatch, dc_layer=object())
    assert context["use_dc"] is True
    assert torch.equal(context["measured_kspace"], x)
    assert torch.equal(context["kernel_source"], x + 1.0)


def test_kernel_source_validation_without_a_dc_layer_keeps_dc_off(monkeypatch):
    context, _ = _validation_context(monkeypatch, dc_layer=None)
    assert context["use_dc"] is False
    assert context["measured_kspace"] is None

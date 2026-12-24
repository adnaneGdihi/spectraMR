"""The flat-buffer parameter order handed to ZeRO, and the resume guard on it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors  # noqa: E402

from spectramr.infrastructure.distributed.checkpoint_adapters_deepspeed import (  # noqa: E402
    DeepSpeedCheckpointAdapter,
)
from spectramr.infrastructure.distributed.deepspeed_backend import runtime  # noqa: E402
from spectramr.infrastructure.distributed.deepspeed_backend.flat_order import (  # noqa: E402
    FLAT_ORDER_KEY,
    align_flat_buffer_order,
    check_flat_order,
    flat_buffer_element_size,
    flat_order_digest,
    refuse_round_robin_gradients,
)


class _GatedConv(nn.Module):
    """A (1,)-shaped gate registered before a conv: the shape that misaligned V100 convs."""

    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.conv = nn.Conv2d(128, 128, 1)
        self.qk_log_scale = nn.Parameter(torch.zeros(1, 4, 1, 1))
        self.proj = nn.Conv2d(128, 256, 1)


def _flat_views(params: list[torch.Tensor]) -> list[torch.Tensor]:
    # What ZeRO-1/2 does to each group: one flat buffer, every parameter a view of it.
    flat = _flatten_dense_tensors([p.detach() for p in params])
    return list(_unflatten_dense_tensors(flat, params))


def test_conv_weights_are_16_byte_aligned_in_the_flat_buffer():
    model = _GatedConv()
    opt = torch.optim.AdamW(model.parameters())
    before = _flat_views(opt.param_groups[0]["params"])
    assert before[1].data_ptr() % 16 != 0  # conv.weight sits 4 bytes after gamma

    assert align_flat_buffer_order(opt, element_size=4) == 6  # every position after gamma shifts
    params = opt.param_groups[0]["params"]
    assert params[-1] is model.gamma  # a 4-element fp32 qk_log_scale is 16 bytes and stays
    views = dict(zip(map(id, params), _flat_views(params), strict=True))
    for w in (model.conv.weight, model.proj.weight, model.conv.bias, model.proj.bias):
        assert views[id(w)].data_ptr() % 16 == 0
    assert {id(p) for p in params} == {id(p) for p in model.parameters()}


def test_aligned_groups_keep_their_order():
    model = nn.Sequential(nn.Conv2d(8, 16, 3), nn.Conv2d(16, 8, 1))
    opt = torch.optim.AdamW(model.parameters())
    order = [id(p) for p in opt.param_groups[0]["params"]]
    assert align_flat_buffer_order(opt) == 0
    assert [id(p) for p in opt.param_groups[0]["params"]] == order


def _engine(model: nn.Module, *, aligned: bool) -> SimpleNamespace:
    # A ZeRO-1/2 engine as the guard sees it: the module and the flat groups' param order.
    opt = torch.optim.AdamW(model.parameters())
    if aligned:
        align_flat_buffer_order(opt)
    return SimpleNamespace(
        module=model, optimizer=SimpleNamespace(bit16_groups=[list(opt.param_groups[0]["params"])])
    )


def test_matching_order_passes():
    engine = _engine(_GatedConv(), aligned=True)
    check_flat_order(engine, flat_order_digest(engine), where="ckpt")


def test_mismatched_recorded_order_raises():
    model = _GatedConv()
    pre_fix = flat_order_digest(_engine(model, aligned=False))
    with pytest.raises(RuntimeError, match="different flat-buffer parameter order"):
        check_flat_order(_engine(model, aligned=True), pre_fix, where="ckpt")


def test_legacy_checkpoint_with_moved_params_raises():
    with pytest.raises(RuntimeError, match="predates the 16-byte alignment reorder"):
        check_flat_order(_engine(_GatedConv(), aligned=True), None, where="ckpt")


def test_legacy_checkpoint_without_moved_params_passes():
    model = nn.Sequential(nn.Conv2d(8, 16, 3), nn.Conv2d(16, 8, 1))
    check_flat_order(_engine(model, aligned=True), None, where="ckpt")


class _SavingEngine(SimpleNamespace):
    def save_checkpoint(self, root, tag, client_state):
        self.client_state = dict(client_state)

    def load_checkpoint(self, root, tag, **_kw):
        return root, dict(self.client_state)


def test_adapter_records_the_order_and_refuses_a_legacy_tag(tmp_path):
    base = _engine(_GatedConv(), aligned=True)
    engine = _SavingEngine(module=base.module, optimizer=base.optimizer)
    adapter = DeepSpeedCheckpointAdapter()
    models = {"generator": engine}
    adapter.save_native(models=models, checkpoint_dir=tmp_path, tag="t", client_state={"step": 3})
    assert engine.client_state[FLAT_ORDER_KEY] == flat_order_digest(engine)
    assert adapter.load_native(models=models, checkpoint_dir=tmp_path, tag="t").client_state == {
        "step": 3
    }
    del engine.client_state[FLAT_ORDER_KEY]
    with pytest.raises(RuntimeError, match="predates"):
        adapter.load_native(models=models, checkpoint_dir=tmp_path, tag="t")
    adapter.load_native(models=models, checkpoint_dir=tmp_path, tag="t", module_only=True)


def test_half_precision_buffers_align_on_8_elements():
    model = _GatedConv()
    opt = torch.optim.AdamW(model.parameters())
    size = flat_buffer_element_size({"bf16": {"enabled": True}}, opt)
    assert size == 2
    align_flat_buffer_order(opt, element_size=size)
    assert opt.param_groups[0]["params"][-2:] == [model.gamma, model.qk_log_scale]
    assert flat_buffer_element_size({}, opt) == 4


def test_bf16_optimizer_groups_are_recorded_and_checked():
    # DeepSpeed's BF16_Optimizer (bf16 + ZeRO-1 + fp32 grad accumulation) flattens bf16_groups.
    model = _GatedConv()
    aligned = _engine(model, aligned=True).optimizer.bit16_groups
    natural = _engine(model, aligned=False).optimizer.bit16_groups
    live = SimpleNamespace(module=model, optimizer=SimpleNamespace(bf16_groups=aligned))
    pre = SimpleNamespace(module=model, optimizer=SimpleNamespace(bf16_groups=natural))
    assert flat_order_digest(live) is not None
    with pytest.raises(RuntimeError, match="different flat-buffer parameter order"):
        check_flat_order(live, flat_order_digest(pre), where="ckpt")
    with pytest.raises(RuntimeError, match="predates"):
        check_flat_order(live, None, where="ckpt")


def test_unrecognised_flat_groups_raise():
    model = _GatedConv()
    flat = SimpleNamespace(param_groups=[{"params": [torch.zeros(8)]}])  # partitions, not params
    with pytest.raises(RuntimeError, match="does not read"):
        flat_order_digest(SimpleNamespace(module=model, optimizer=flat))


def test_round_robin_gradients_are_refused_across_ranks():
    config = {"zero_optimization": {"stage": 2, "round_robin_gradients": True}}
    with pytest.raises(ValueError, match="round_robin_gradients"):
        refuse_round_robin_gradients(config, world_size=2)
    refuse_round_robin_gradients(config, world_size=1)
    refuse_round_robin_gradients({"zero_optimization": {"stage": 2}}, world_size=4)


def _fake_deepspeed(seen: list) -> SimpleNamespace:
    def initialize(*, model, optimizer, lr_scheduler, config):
        seen.append(list(optimizer.param_groups[0]["params"]))
        return model, optimizer, None, lr_scheduler

    return SimpleNamespace(initialize=initialize)


def test_engine_construction_aligns_before_deepspeed_flattens(monkeypatch):
    seen: list = []
    monkeypatch.setattr(runtime, "require_deepspeed", lambda: _fake_deepspeed(seen))
    model = _GatedConv()
    opt = torch.optim.AdamW(model.parameters())
    runtime.initialize_deepspeed_engine(
        model=model, optimizer=opt, lr_scheduler=None, config={"zero_optimization": {"stage": 2}}
    )
    views = dict(zip(map(id, seen[0]), _flat_views(seen[0]), strict=True))
    assert seen[0][-1] is model.gamma
    for w in (model.conv.weight, model.proj.weight):
        assert views[id(w)].data_ptr() % 16 == 0


def test_engine_construction_refuses_round_robin_across_ranks(monkeypatch):
    monkeypatch.setattr(runtime, "require_deepspeed", lambda: _fake_deepspeed([]))
    monkeypatch.setattr(runtime, "_world_size", lambda: 2)
    model = _GatedConv()
    with pytest.raises(ValueError, match="round_robin_gradients"):
        runtime.initialize_deepspeed_engine(
            model=model,
            optimizer=torch.optim.AdamW(model.parameters()),
            lr_scheduler=None,
            config={"zero_optimization": {"stage": 2, "round_robin_gradients": True}},
        )

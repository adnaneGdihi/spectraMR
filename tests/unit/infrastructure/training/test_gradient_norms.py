"""Per-layer gradient share and update ratio: invariant to loss scaling, read from the weights."""

from __future__ import annotations

import csv

import pytest
import torch

from spectramr.infrastructure.training.gradient_norms import CSV_NAME, GradientNorms

pytestmark = pytest.mark.unit


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Tanh(), torch.nn.Linear(3, 2))


def _step(model, rec, iteration, *, scale=1.0, lr=0.1, step=True):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    rec.before_step(iteration, model)
    opt.zero_grad(set_to_none=True)
    loss = model(torch.ones(5, 4)).pow(2).sum() * scale
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    if step:
        if scale != 1.0:  # what GradScaler.step does: unscale, then step
            for p in model.parameters():
                p.grad.div_(scale)
        opt.step()
    return rec.after_step(iteration, model), grads


def _rows(tmp_path):
    with (tmp_path / "analysis" / "gradient_logs" / CSV_NAME).open() as fh:
        return list(csv.DictReader(fh))


def test_update_ratio_is_the_applied_sgd_step(tmp_path):
    model = _model()
    w0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    summary, grads = _step(model, GradientNorms(tmp_path, 10), 10, lr=0.1)
    rows = {r["layer"]: r for r in _rows(tmp_path)}
    for name, g in grads.items():
        expected = 0.1 * g.norm() / w0[name].norm()
        assert float(rows[name]["update_ratio"]) == pytest.approx(expected.item(), rel=1e-5)
    shares = [float(r["grad_share"]) for r in rows.values()]
    assert sum(s * s for s in shares) == pytest.approx(1.0, rel=1e-5)
    assert summary["update_ratio_max"] == max(float(r["update_ratio"]) for r in rows.values())


def test_grad_share_is_invariant_to_loss_scaling(tmp_path):
    _step(_model(), GradientNorms(tmp_path / "a", 1), 1)
    _step(_model(), GradientNorms(tmp_path / "b", 1), 1, scale=1024.0)
    a = {r["layer"]: float(r["grad_share"]) for r in _rows(tmp_path / "a")}
    b = {r["layer"]: float(r["grad_share"]) for r in _rows(tmp_path / "b")}
    assert a == pytest.approx(b, rel=1e-5)


def test_unsampled_and_accumulation_steps_write_nothing(tmp_path):
    rec = GradientNorms(tmp_path, 10)
    assert _step(_model(), rec, 7)[0] is None  # off the cadence: nothing copied
    assert rec._before is None
    assert _step(_model(), rec, 10, step=False)[0] is None  # gradients, but no optimizer step
    assert not (tmp_path / "analysis").exists()


def test_tensorboard_receives_summary_and_per_layer_scalars(tmp_path):
    calls = []

    class Writer:
        def scalars(self, values, step, prefix):
            calls.append((prefix, step, values))

    model = _model()
    rec = GradientNorms(tmp_path, 5)
    rec.before_step(5, model)
    model(torch.ones(2, 4)).sum().backward()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    rec.after_step(5, model, Writer())
    prefixes = {c[0] for c in calls}
    assert prefixes == {"train/gradients", "train/update_ratio", "train/grad_share"}
    per_layer = next(c[2] for c in calls if c[0] == "train/update_ratio")
    assert "0/weight" in per_layer and "2/bias" in per_layer


def test_sharded_parameters_are_measured_on_the_local_shard(tmp_path):
    """FSDP2 parameters are DTensors: ``.tolist()`` refuses them, and a reduction would hang."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,))
        plain, sharded = _model(), _model()
        for layer in list(sharded.children())[::2]:
            for name, p in list(layer.named_parameters()):
                shard = distribute_tensor(p.detach().clone(), mesh, [Shard(0)])
                setattr(layer, name, torch.nn.Parameter(shard))
        summaries = []
        for tag, model in (("plain", plain), ("sharded", sharded)):
            rec = GradientNorms(tmp_path / tag, 10)
            rec.before_step(10, model)
            with torch.no_grad():
                for p in model.parameters():
                    p.grad = torch.ones_like(p)
                    p.sub_(p.grad, alpha=0.1)
            summaries.append(rec.after_step(10, model))
        assert summaries[1] == pytest.approx(summaries[0])
    finally:
        dist.destroy_process_group()


def test_released_parameters_are_reported_once_and_never_logged_as_zero(tmp_path, caplog):
    """ZeRO-3 leaves an empty placeholder between steps; it has no norm to report."""
    model = _model()
    for p in model.parameters():
        p.data = torch.empty(0)
    rec = GradientNorms(tmp_path, 10)
    for step in (10, 20):
        rec.before_step(step, model)
        assert rec.after_step(step, model) is None
    assert sum("not held on this rank" in r.message for r in caplog.records) == 1

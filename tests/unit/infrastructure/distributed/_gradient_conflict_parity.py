"""Two-rank harness: the gradient-conflict recorder armed vs unarmed through StepExecutor.

Each rank trains one small conv net for ``STEPS`` optimizer steps on a two-term loss,
first unarmed and then with the recorder armed on every micro-batch, from the same seed
and batches, and saves the weights after each optimizer step. The recorder is built as
production builds it, from a real ``config.parallel``: both ranks measure (symmetric),
rank 0 alone writes. Rank 0 also records single-process reference cosines on its own
batch, and every rank counts the gradient reductions that run inside the recorder.
A variant's ``plant`` expects the armed run to raise on both ranks: ``term_mismatch``
(rank 1 drops a term), ``off_graph`` (sharded inputs), ``raise_before_backward`` and
``raise_in_backward`` (rank 1 raises before, or instead of, the extra backwards) and
``sum_mismatch`` (rank 0's loss is not its terms' sum, rank 1's
loss is NaN, which skips the check there).
"""

from __future__ import annotations

import contextlib
import csv
import datetime
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

WORLD = 2
STEPS = 3


def _net() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 2, 3, padding=1),
    )  # fmt: skip


def _batch(micro: int, rank: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1000 * micro + rank)
    return torch.randn(2, 2, 16, 16, generator=g).to(device), torch.randn(
        2, 2, 16, 16, generator=g
    ).to(device)


def _helper() -> SimpleNamespace:
    return SimpleNamespace(get_autocast_context=contextlib.nullcontext, scaler=None)


def parallel_config(variant: dict):
    """The ``config.parallel`` block a variant stands for (the schema validates the knobs)."""
    from spectramr.config.schemas.base import ParallelismConfigSchema

    if variant["backend"] == "fsdp":
        return ParallelismConfigSchema(
            strategy="fsdp",
            # 150: the two larger convs become their own units, the last (146) stays in the root.
            fsdp={"enabled": True, "sharding_strategy": variant["sharding"],
                  "auto_wrap_policy": "size_based", "min_num_params": 150},
        )  # fmt: skip
    if variant["backend"] == "deepspeed":
        return ParallelismConfigSchema(
            strategy="deepspeed",
            deepspeed={"enabled": True, "zero_stage": variant["zero_stage"]},
        )
    return ParallelismConfigSchema(
        strategy="ddp",
        find_unused_parameters=variant.get("find_unused_parameters", False),
        gradient_as_bucket_view=variant.get("gradient_as_bucket_view", False),
        static_graph=variant.get("static_graph", False),
    )


def settings(variant: dict) -> SimpleNamespace:
    """The run settings the recorder's admission reads: the variant's parallel, float32."""
    from spectramr.config.schemas.optimization import CompileConfigSchema, PrecisionConfigSchema

    return SimpleNamespace(
        parallel=parallel_config(variant),
        optimization=SimpleNamespace(precision=PrecisionConfigSchema(), compile=CompileConfigSchema()),
    )


def _ddp(net: nn.Module, device: torch.device, variant: dict, accum: int):
    from spectramr.infrastructure.distributed.strategies import wrap_with_ddp
    from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
    from spectramr.infrastructure.training.step_executor import StepExecutor

    model = wrap_with_ddp(net.to(device), parallel_config(variant), device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    executor = StepExecutor(_helper(), AMPPolicy(), gradient_accumulation_steps=accum)
    return model, opt, executor


def _fsdp(net: nn.Module, device: torch.device, variant: dict, accum: int):
    from spectramr.infrastructure.distributed.fsdp_wrap import maybe_wrap_with_fsdp
    from spectramr.infrastructure.distributed.mesh import build_parallel_mesh
    from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
    from spectramr.infrastructure.training.step_executor import StepExecutor

    parallel = parallel_config(variant)
    mesh = build_parallel_mesh(parallel, device_type=device.type, local_world_size=WORLD)
    model = maybe_wrap_with_fsdp(net.to(device), parallel, None, device, mesh=mesh.device_mesh)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    executor = StepExecutor(_helper(), AMPPolicy(), gradient_accumulation_steps=accum)
    return model, opt, executor


def _full_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Unwrapped, unsharded weights on the host (FSDP2's DTensors gather on every rank)."""
    from spectramr.core.module_utils import unwrap_model

    state = unwrap_model(model).state_dict()
    return {k: getattr(v, "full_tensor", lambda v=v: v)().detach().cpu().clone() for k, v in state.items()}


def _terms(out: torch.Tensor, y: torch.Tensor, tv_weight: float) -> dict:
    return {"l1": ((out - y).abs().mean(), 1.0), "tv": (out.diff(dim=-1).pow(2).mean(), tv_weight)}


def _reference(state: dict, x: torch.Tensor, y: torch.Tensor, module: str | None) -> list[float]:
    """cos, norm_l1, norm_tv of a single-process copy on this batch, over the same scope."""
    net = _net()
    net.load_state_dict(state)
    scope = net.get_submodule(module) if module else net
    params = list(scope.parameters())
    terms = [w * v for v, w in _terms(net(x.cpu()), y.cpu(), 0.3).values()]
    g = [torch.cat([t.reshape(-1) for t in torch.autograd.grad(t, params, retain_graph=True)]) for t in terms]
    return [float(g[0] @ g[1] / (g[0].norm() * g[1].norm())), float(g[0].norm()), float(g[1].norm())]


@contextlib.contextmanager
def _count_reduces(rec, counts: dict[str, int]):
    """Count FSDP2 gradient reductions inside the recorder's extra backwards, and outside."""
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as group

    real, after, inside = group.foreach_reduce, rec.after_closure, [False]

    def reduce(*a, **k):
        counts["in_recorder" if inside[0] else "outside"] += 1
        return real(*a, **k)

    def observed(**kw):
        inside[0] = True
        try:
            after(**kw)
        finally:
            inside[0] = False

    group.foreach_reduce, rec.after_closure = reduce, observed
    try:
        yield
    finally:
        group.foreach_reduce = real


def ds_settings(zero_stage: int, accum: int) -> SimpleNamespace:
    """The settings ``build_deepspeed_config`` renders, with the block through the real schema."""
    from spectramr.config.schemas.base import ParallelismConfigSchema
    from tests.utils.config_block_stub import block_stub
    from tests.utils.data_config_stub import DataConfigStub

    parallel = ParallelismConfigSchema(
        strategy="deepspeed",
        deepspeed={
            "enabled": True,
            "zero_stage": zero_stage,
            "steps_per_print": 10_000,
            # >= 2 buckets on the 1.2k-parameter net, above its largest tensor (576), so
            # ZeRO takes the ordinary bucket path, not the oversized-parameter one. Every
            # other zero_optimization key stays at the schema default the arms run.
            "reduce_bucket_size": 700,
            "allgather_bucket_size": 700,
        },
    )
    optimization = block_stub(
        "optimization",
        gradient_accumulation_steps=accum,
        gradient_clip_value=1.0,
        enable_gradient_clipping=True,
        use_amp=False,
        amp_dtype=None,
    )
    return SimpleNamespace(
        parallel=parallel, data=DataConfigStub(batch_size=2), optimization=optimization
    )


def _deepspeed(net: nn.Module, device: torch.device, variant: dict, accum: int):
    from spectramr.infrastructure.distributed.deepspeed_backend.config_builder import (
        build_deepspeed_config,
    )
    from spectramr.infrastructure.distributed.deepspeed_backend.runtime import (
        DeepSpeedStepPolicy,
        initialize_deepspeed_engine,
    )
    from spectramr.infrastructure.training.step_executor import StepExecutor

    ds_config = build_deepspeed_config(ds_settings(variant["zero_stage"], accum))
    net = net.to(device)
    engine, ds_opt, _ = initialize_deepspeed_engine(
        model=net,
        optimizer=torch.optim.Adam(net.parameters(), lr=1e-2),
        lr_scheduler=None,
        config=ds_config,
    )
    policy = DeepSpeedStepPolicy()
    policy.register(ds_opt, engine)
    executor = StepExecutor(_helper(), policy, gradient_accumulation_steps=accum)
    executor.adopt_step_policy(policy)
    return engine, ds_opt, executor


def _reported_sum(terms: dict) -> torch.Tensor:
    """Report the terms whose weight is not 0, as the step engine does, and return their sum."""
    from spectramr.core.step0_probe import report_weighted_terms

    live = {name: vw for name, vw in terms.items() if vw[1] != 0}
    report_weighted_terms(live)
    return sum(weight * value for value, weight in live.values())


def _train(
    device: torch.device, rank: int, variant: dict, accum: int, run_dir: str | None
) -> tuple[list[dict[str, torch.Tensor]], dict]:
    from spectramr.core.module_utils import unwrap_model
    from spectramr.infrastructure.training import gradient_conflict as gc

    build = {"deepspeed": _deepspeed, "fsdp": _fsdp}.get(variant["backend"], _ddp)
    model, opt, executor = build(_net(), device, variant, accum)
    fsdp = variant["backend"] == "fsdp"
    assert fsdp or unwrap_model(model) is not model  # FSDP2 shards in place, no wrapper
    rec, seen = None, {"refs": [], "counts": {"in_recorder": 0, "outside": 0}}
    tv_weight = 0.0 if variant.get("plant") == "term_mismatch" and rank == 1 else 0.3
    if run_dir is not None:
        rec_kw = {"scope": variant.get("scope", "all"), "module": variant.get("module")}
        if variant["backend"] == "deepspeed":  # refused in production; armed here as evidence
            from unittest import mock

            from spectramr.infrastructure.training.gradient_conflict_admissibility import Admission

            with mock.patch.object(
                gc, "gradient_conflict_admission", lambda *_a, **_k: Admission(True, None, 0)
            ):
                rec = gc.GradientConflict(run_dir, 1, config=settings(variant), **rec_kw)
        else:
            rec = gc.GradientConflict(run_dir, 1, config=settings(variant), **rec_kw)
        assert rec.writes == (rank == 0) and rec.world_size == WORLD
        if variant.get("plant") == "off_graph":  # the module's own parameters: FSDP2 shards
            gc.gci.fsdp_unsharded_leaves = lambda _model, params: list(params)
        planted = {"raise_before_backward": "check_graph_leaves", "raise_in_backward": "accumulate_gram"}
        if variant.get("plant") in planted and rank == 1:

            def failing(*_a, **_k):
                raise RuntimeError("planted failure inside the measurement")

            setattr(gc.gci, planted[variant["plant"]], failing)
    weights = []
    counting = _count_reduces(rec, seen["counts"]) if rec is not None and fsdp else contextlib.nullcontext()
    with counting:
        for micro in range(STEPS * accum):
            x, y = _batch(micro, rank, device)
            if rec is not None and variant["backend"] != "deepspeed":
                state = _full_state(model)  # a collective under FSDP2: every rank
                if rank == 0:
                    seen["refs"].append(_reference(state, x, y, variant.get("module")))

            def closure(x=x, y=y):
                loss = _reported_sum(_terms(model(x), y, tv_weight))
                if variant.get("plant") == "sum_mismatch" and rec is not None:
                    return loss + 1.0 if rank == 0 else loss * float("nan")
                return loss

            step = {"optimizer": opt, "closure": closure, "model": model, "name": "generator"}
            with rec.step(micro) if rec is not None else contextlib.nullcontext():
                executor.execute_step(step, epoch=0, global_step=micro)
            if (micro + 1) % accum == 0:
                weights.append(_full_state(model))
    return weights, seen


def use_cpu_deepspeed(rank: int) -> None:
    """Run DeepSpeed on CPU gloo in this worker: CPU accelerator, plain gloo collectives.

    Call before ``deepspeed`` is imported in the process. The shm all-reduce op needs a
    JIT build (ninja) and is a CPU-only fast path, so gloo collectives stand in for it.
    """
    import importlib

    os.environ["DS_ACCELERATOR"] = "cpu"
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(WORLD))
    importlib.import_module("deepspeed.comm.torch").build_shm_op = lambda: None


def worker(rank: int, store: str, variant: dict, accum: int, out_dir: str) -> None:
    gpu = variant["dist"] == "nccl"
    if gpu:
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
        if variant["backend"] == "deepspeed":
            use_cpu_deepspeed(rank)
    # Any bit drift is then the recorder's, not a nondeterministic kernel's.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    # A planted mismatch must raise, not hang: a short timeout turns a hang into a failure.
    timeout = datetime.timedelta(seconds=60 if variant.get("plant") else 600)
    torch.distributed.init_process_group(
        variant["dist"], init_method=f"file://{store}", rank=rank, world_size=WORLD, timeout=timeout
    )
    try:
        plain, _ = _train(device, rank, variant, accum, None)
        saved: dict = {"plain": plain}
        try:
            saved["armed"], saved["seen"] = _train(device, rank, variant, accum, os.path.join(out_dir, "run"))
        except RuntimeError as exc:
            if not variant.get("plant"):
                raise
            saved["error"] = str(exc)
        torch.save(saved, Path(out_dir) / f"rank{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


def run(variant: dict, accum: int, tmp: str) -> SimpleNamespace:
    """Spawn both ranks; return their saved weights and the shared CSV's rows."""
    from spectramr.infrastructure.training.gradient_conflict import CSV_NAME

    out_dir = os.path.join(tmp, "out")
    os.makedirs(out_dir)
    torch.multiprocessing.spawn(
        worker, args=(os.path.join(tmp, "store"), variant, accum, out_dir), nprocs=WORLD
    )
    ranks = [torch.load(Path(out_dir) / f"rank{r}.pt") for r in range(WORLD)]
    csv_path = Path(out_dir) / "run" / "analysis" / "gradient_logs" / CSV_NAME
    rows = []
    if csv_path.exists():
        with csv_path.open() as fh:
            rows = list(csv.DictReader(fh))
    return SimpleNamespace(ranks=ranks, rows=rows, expected_rows=STEPS * accum)


def assert_matches_the_reference(result: SimpleNamespace) -> None:
    """Rank 0's rows equal a single-process copy's cos and norms on rank 0's batch."""
    refs = result.ranks[0]["seen"]["refs"]
    assert len(result.rows) == len(refs) == result.expected_rows
    for row in result.rows:
        cos, n1, n2 = refs[int(row["iteration"])]
        got = [float(row["cos"]), float(row["norm_i"]), float(row["norm_j"])]
        torch.testing.assert_close(got, [cos, n1, n2], rtol=1e-5, atol=1e-6)


def assert_no_reduction_inside_the_recorder(result: SimpleNamespace) -> None:
    """The extra backwards reduce nothing (``.grad`` stays empty); the real ones still do."""
    for r, saved in enumerate(result.ranks):
        counts = saved["seen"]["counts"]
        assert counts["in_recorder"] == 0, f"rank {r} reduced inside the recorder: {counts}"
        assert counts["outside"] > 0, f"rank {r} counted no real reduction: {counts}"


def assert_every_rank_raised(result: SimpleNamespace, *match: str) -> None:
    """A planted fault raises on both ranks (none hangs into the timeout) and writes no row.

    One ``match`` applies to every rank; several are matched rank by rank.
    """
    for r, saved in enumerate(result.ranks):
        want = match[r] if len(match) > 1 else match[0]
        assert saved.get("error") and want in saved["error"], f"rank {r}: {saved.get('error')!r}"
    assert result.rows == []


def assert_bit_identical(result: SimpleNamespace) -> None:
    """Armed equals unarmed after every step on every rank, and the ranks agree."""
    for r, saved in enumerate(result.ranks):
        assert len(saved["plain"]) == len(saved["armed"]) == STEPS
        for step, (a, b) in enumerate(zip(saved["plain"], saved["armed"], strict=True)):
            for key in a:
                assert torch.equal(a[key], b[key]), (
                    f"rank {r} step {step} {key}: armed drifted by "
                    f"{(a[key] - b[key]).abs().max().item():.3e}"
                )
    for step in range(STEPS):
        for key, ref in result.ranks[0]["plain"][step].items():
            assert torch.equal(ref, result.ranks[1]["plain"][step][key]), (
                f"ranks disagree at step {step} {key}: gradients were not all-reduced"
            )


def assert_rank0_rows(result: SimpleNamespace) -> None:
    """One pair row per micro-batch, written once (rank 0), stamped with the real world size."""
    assert len(result.rows) == result.expected_rows, (
        f"{len(result.rows)} rows for {result.expected_rows} sampled micro-batches: "
        "every rank appended to the shared CSV"
    )
    assert {r["world_size"] for r in result.rows} == {str(WORLD)}

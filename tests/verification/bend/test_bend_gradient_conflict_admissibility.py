"""``gradient_conflict_admissibility`` matches the proven admission model.

Each argument is classified by the test from the documented contract, never through the
function under test. The domain is every schema strategy plus an unknown name, the FSDP
sharding mode (None, every schema mode, an unknown name), each model-parallel size in
{1, 2}, world size in {0, 1, 2, 4} and the boolean switches, in three layered products:
every axis combination, every strategy-level setting with the fsdp switches all off or
all on, and every combination of the fsdp switches. A verdict is compared as (admitted,
REASONS key, writer rank).
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace as Ns
from typing import get_args

import gradient_conflict_mutants as mutants
import pytest
from bend_toolchain import BEND_ROOT, bend_bool, cases_program, caught, mismatches, plant

from spectramr.config.schemas.base import FSDPShardingStrategy, ParallelStrategy
from spectramr.infrastructure.training import gradient_conflict_admissibility as gca

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "gradient_conflict_admissibility" / "model.bend"

STRATEGIES = [*get_args(ParallelStrategy), "megatron"]
SHARDS = [None, *get_args(FSDPShardingStrategy), "ring_shard"]
WORLDS = [0, 1, 2, 4]
BOOL = [False, True]
SIZES = [1, 2]
AXES = list(itertools.product(SIZES, SIZES, SIZES, BOOL))

# (strategy, static_graph, sync_batch_norm, module_compile, fsdp sharding, fsdp cpu_offload,
#  fsdp fp16, tensor, pipeline, context, spatial, world)
_AXES = [
    (s, False, sbn, mc, "full_shard", False, False, *ax, ws)
    for s, ax, ws, sbn, mc in itertools.product(STRATEGIES, AXES, WORLDS, BOOL, BOOL)
]
_SETTINGS = [
    (s, sg, sbn, mc, sh, on, on, 1, 1, 1, False, ws)
    for s, sh, sg, sbn, mc, on, ws in itertools.product(
        STRATEGIES, SHARDS, BOOL, BOOL, BOOL, BOOL, WORLDS
    )
]
_SWITCHES = [
    (s, sg, False, mc, sh, co, fp, 1, 1, 1, False, ws)
    for s, sh, sg, mc, co, fp, ws in itertools.product(
        STRATEGIES, SHARDS, BOOL, BOOL, BOOL, BOOL, [1, 2]
    )
]
CASES = list(dict.fromkeys(_AXES + _SETTINGS + _SWITCHES))
CHUNK = 2500

STRAT = {
    "none": "M.StNone{}",
    "dp": "M.StDp{}",
    "ddp": "M.StDdp{}",
    "fsdp": "M.StFsdp{}",
    "deepspeed": "M.StDeepspeed{}",
}
SHARD = {
    None: "M.ShMissing{}",
    "full_shard": "M.ShFull{}",
    "shard_grad_op": "M.ShGradOp{}",
    "no_shard": "M.ShNo{}",
    "hybrid_shard": "M.ShHybrid{}",
}

# The model's Why constructors, in declaration order, with the REASONS key each stands for.
WHY = [
    ("Clear", None),
    ("WorldSize", "world_size"),
    ("TensorParallel", "tensor_parallel"),
    ("PipelineParallel", "pipeline_parallel"),
    ("ContextParallel", "context_parallel"),
    ("SpatialParallel", "spatial_parallel"),
    ("SyncBatchNorm", "sync_batch_norm"),
    ("CompileMultiRank", "compile_multi_rank"),
    ("NoneMultiRank", "none_multi_rank"),
    ("DpReplicas", "dp"),
    ("DdpStaticGraph", "ddp_static_graph"),
    ("FsdpShardingMissing", "fsdp_sharding_missing"),
    ("FsdpHybridShard", "fsdp_hybrid_shard"),
    ("FsdpShardingUnknown", "fsdp_sharding_unknown"),
    ("FsdpCpuOffload", "fsdp_cpu_offload"),
    ("FsdpCompile", "fsdp_compile"),
    ("FsdpFp16", "fsdp_fp16"),
    ("DsBackwardHooks", "deepspeed_backward_hooks"),
    ("UnknownStrategy", "unknown_strategy"),
]
KEY_INDEX = {key: i for i, (_, key) in enumerate(WHY)}
TEXT_TO_KEY = {text: key for key, text in gca.REASONS.items()}


def _code(admission) -> int:
    key = None if admission.reason is None else TEXT_TO_KEY[admission.reason]
    return int(admission.admitted) + 2 * KEY_INDEX[key] + 64 * admission.writer_rank


_b = bend_bool


def _world(ws: int) -> str:
    return "M.WZero{}" if ws < 1 else ("M.WOne{}" if ws == 1 else "M.WMany{}")


def _bend_call(case) -> str:
    s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, ws = case
    return (
        f"out(M.decide({STRAT.get(s, 'M.StOther{}')}, {_b(sg)}, {_b(sbn)}, {_b(mc)}, "
        f"{SHARD.get(sh, 'M.ShOther{}')}, {_b(co)}, {_b(fp)}, "
        f"{', '.join(map(_b, (tp > 1, pp > 1, cp > 1, sp)))}, {_world(ws)}))"
    )


def _bend_program(cases) -> str:
    whys = "".join(f"    case M.{name}{{}}:\n      {i}\n" for i, (name, _) in enumerate(WHY))
    defs = (
        f"def why_index(w: M.Why) -> U32:\n  match w:\n{whys}\n"
        "def flag(b: Bool) -> U32:\n  match b:\n"
        "    case True{}:\n      1\n    case False{}:\n      0\n\n"
        "def out(a: M.Adm) -> U32:\n  match a:\n    case M.Adm{+o, +w, +r}:\n"
        "      U32.add(flag(o), U32.add(U32.mul(2, why_index(w)), U32.mul(64, r)))\n"
    )
    return cases_program(map(_bend_call, cases), defs=defs)


def _python_side(case, decide=gca.gradient_conflict_admissibility) -> int:
    s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, ws = case
    return _code(
        decide(
            strategy=s,
            static_graph=sg,
            sync_batch_norm=sbn,
            module_compile=mc,
            fsdp_sharding=sh,
            fsdp_cpu_offload=co,
            fsdp_fp16=fp,
            tensor_parallel=tp,
            pipeline_parallel=pp,
            context_parallel=cp,
            spatial_parallel=sp,
            world_size=ws,
        )
    )


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[tuple, int]:
    chunks = (_bend_program(CASES[i : i + CHUNK]) for i in range(0, len(CASES), CHUNK))
    codes = bend_cases("gradient_conflict_admissibility", chunks, model=MODEL)
    return dict(zip(CASES, codes, strict=True))


def test_the_model_names_every_reason() -> None:
    assert len(TEXT_TO_KEY) == len(gca.REASONS), "two REASONS keys share one text"
    assert {key for _, key in WHY} - {None} == set(gca.REASONS)


def test_python_matches_the_proven_model(bend_side) -> None:
    bad = mismatches(bend_side, _python_side, bend_side.values())
    assert not bad, (len(bad), bad[:5])


def test_cases_cover_every_route(bend_side) -> None:
    hit = {code // 2 % 32 for code in bend_side.values()}
    assert hit == set(range(len(WHY))), sorted(set(range(len(WHY))) - hit)
    for strategy in ("none", "ddp", "fsdp"):
        assert {bend_side[c] % 2 for c in CASES if c[0] == strategy} == {0, 1}, strategy
    assert {code // 64 for code in bend_side.values()} == {0}


def _config(case) -> Ns:
    s, sg, sbn, mc, sh, co, fp, tp, pp, cp, sp, _ = case
    # static_graph is unread under fsdp, so it picks which surface declares the precision:
    # parallel.fsdp.mixed_precision, or optimization.precision through resolve_fsdp_precision.
    explicit = ("fp16" if fp else "bf16") if sg else None
    return Ns(
        parallel=Ns(
            strategy=s,
            static_graph=sg,
            sync_batch_norm=sbn,
            fsdp=Ns(sharding_strategy=sh, cpu_offload=co, mixed_precision=explicit),
            mesh=Ns(tensor=tp, pipeline=pp, context=cp, spatial=2 if sp else 1),
        ),
        optimization=Ns(
            precision=Ns(enabled=not sg, dtype="float16" if fp else "float32"),
            compile=Ns(enabled=mc),
        ),
    )


# The adapter blanks fsdp settings off fsdp; the irrelevance laws prove the model's verdict
# does not depend on them there, so the unblanked case is the oracle.
ADAPTER_CASES = [c for c in CASES if c[4] in get_args(FSDPShardingStrategy) and c[0] in STRAT]


def _adapter_side(case, admission=gca.gradient_conflict_admission) -> int:
    return _code(admission(_config(case), world_size=case[-1]))


def test_the_config_adapter_matches_the_proven_model(bend_side) -> None:
    bad = [c for c in ADAPTER_CASES if _adapter_side(c) != bend_side[c]]
    assert not bad, (len(bad), bad[:5])


@pytest.mark.parametrize("name", sorted(mutants.DECISION))
def test_planted_python_mutation_is_caught(name, bend_side) -> None:
    mutant = plant(gca, *mutants.DECISION[name], "gradient_conflict_admissibility")
    # A reason text outside REASONS is itself a disagreement.
    assert caught(_python_side, bend_side.items(), errors=(KeyError,), decide=mutant), name


@pytest.mark.parametrize("name", sorted(mutants.ADAPTER))
def test_planted_adapter_mutation_is_caught(name, bend_side) -> None:
    mutant = plant(gca, *mutants.ADAPTER[name], "gradient_conflict_admission")
    expected = ((c, bend_side[c]) for c in ADAPTER_CASES)
    assert caught(_adapter_side, expected, errors=(), admission=mutant), name

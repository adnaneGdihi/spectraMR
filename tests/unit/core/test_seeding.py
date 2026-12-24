"""The seed handler: the derivation formula, the plan, the library seeding and its identity with the old one."""

from __future__ import annotations

import pickle
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.core import seed_hash, seeding
from spectramr.core.seed_libraries import seed_libraries
from spectramr.core.seed_streams import STREAM_SPECS, RankClass, SeedStream
from spectramr.core.seeding import (
    SEED_FORMULA,
    SEED_RULE_VERSION,
    Determinism,
    SeedPlan,
    derive_seed,
    worker_init,
)

pytestmark = pytest.mark.unit


def test_formula_goldens() -> None:
    assert SEED_FORMULA == "spectramr-seed/1" and SEED_RULE_VERSION
    assert seeding.stream_hash(42, "mask", ()) == 5098422833038469897
    assert derive_seed(0, "split") == 8095612853815269147
    assert derive_seed(42, "hpo_trial", (3,)) == 5804024030010233224
    assert 0 <= derive_seed(2**62, "noise") < 2**63


def test_encoding_has_no_collisions() -> None:
    assert seeding.stream_hash(1, "mask", ("a|b",)) != seeding.stream_hash(1, "mask", ("a", "b"))
    assert seeding.stream_hash(1, "mask", (1,)) != seeding.stream_hash(1, "mask", ("1",))
    assert seeding.stream_hash(1, "mask", ("ab", "c")) != seeding.stream_hash(1, "mask", ("a", "bc"))


def test_unknown_stream_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match=r"known streams.*mask"):
        derive_seed(1, "nope")


def test_scope_arity_and_types_are_checked() -> None:
    with pytest.raises(ValueError, match="scope"):
        derive_seed(1, "hpo_trial")
    with pytest.raises(ValueError, match="scope"):
        derive_seed(1, "mask", (1, 2))
    with pytest.raises(TypeError):
        derive_seed(1, "hpo_trial", (True,))
    with pytest.raises(TypeError):
        derive_seed(1, "hpo_trial", (1.5,))


def test_shared_streams_equal_across_ranks_and_per_rank_streams_differ() -> None:
    plans = [SeedPlan(master=42, data_rank=r) for r in (0, 1, 2)]
    for stream, spec in STREAM_SPECS.items():
        scope = ("x",) * len(spec.scope) if not spec.scope else (1,) * len(spec.scope)
        values = {p.stream(stream, *scope) for p in plans}
        assert len(values) == (1 if spec.rank is RankClass.SHARED else 3), stream


def test_override_replaces_the_root_and_split_is_independent_of_master() -> None:
    base = SeedPlan(master=1, split=42)
    assert SeedPlan(master=2, split=42).stream("split") == base.stream("split")
    assert SeedPlan(master=1, split=43).stream("split") != base.stream("split")
    pinned = SeedPlan(master=1, overrides=(("mask", 7),))
    assert pinned.stream("mask", "a") == SeedPlan(master=99, overrides=(("mask", 7),)).stream(
        "mask", "a"
    )
    assert pinned.stream("noise") == base.stream("noise")


def test_root_seed_is_the_root_stream_hashes_under() -> None:
    plan = SeedPlan(master=5, split=42, overrides=(("mask", 7),))
    assert (plan.root_seed("data_sample"), plan.root_seed("split"), plan.root_seed("mask")) == (
        5,
        42,
        7,
    )
    assert plan.stream("data_sample", "k") == derive_seed(5, "data_sample", ("k",))
    with pytest.raises(ValueError):
        plan.root_seed("nope")


def test_plan_is_frozen_and_picklable() -> None:
    plan = SeedPlan(5, 6, 1, (("mask", 3),), Determinism.STRICT)
    assert pickle.loads(pickle.dumps(plan)) == plan
    with pytest.raises(AttributeError):
        plan.master = 1  # type: ignore[misc]


def test_generator_is_seeded_from_its_stream() -> None:
    plan = SeedPlan(master=3)
    a = plan.generator("sampler", device="cpu")
    assert torch.equal(
        torch.rand(3, generator=a), torch.rand(3, generator=plan.generator("sampler"))
    )
    assert a.initial_seed() == plan.stream("sampler")


def test_worker_init_installs_the_plan_in_the_worker(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", None)
    plan = SeedPlan(master=11)
    worker_init(plan, 0)
    assert seeding.active_plan() is plan


def test_worker_init_varies_across_epochs_and_workers() -> None:
    plan = SeedPlan(master=9)

    def draw(base: int, worker: int) -> float:
        torch.manual_seed(base + worker)
        worker_init(plan, worker)
        return float(np.random.rand())

    assert draw(100, 0) == draw(100, 0)
    assert draw(100, 0) != draw(200, 0)
    assert draw(100, 0) != draw(100, 1)


def _legacy_seed_everything(seed: int, rank: int) -> None:
    """The body of ``accelerator.seed_everything`` before the handler, RNG part only."""
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def _state() -> tuple:
    return (torch.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())


@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("rank", [0, 1])
def test_seed_libraries_leaves_the_same_rng_state_as_the_old_seed_everything(
    seed: int, rank: int
) -> None:
    _legacy_seed_everything(seed, rank)
    old = _state()
    plan = SeedPlan(master=seed, data_rank=rank)
    assert seed_libraries(plan, "data" if rank else "init") == seed + rank
    new = _state()
    assert torch.equal(old[0], new[0]) and np.array_equal(old[1], new[1]) and old[2] == new[2]


@pytest.fixture
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)


def test_determinism_modes(monkeypatch: pytest.MonkeyPatch, restore_determinism) -> None:
    seed_libraries(SeedPlan(1, determinism=Determinism.OFF), "init")
    assert torch.backends.cudnn.deterministic is False
    seed_libraries(SeedPlan(1, determinism=Determinism.WARN), "init")
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert (
        torch.are_deterministic_algorithms_enabled()
        and torch.is_deterministic_algorithms_warn_only_enabled()
    )
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        seed_libraries(SeedPlan(1, determinism=Determinism.STRICT), "init")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_libraries(SeedPlan(1, determinism=Determinism.STRICT), "init")
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    seed_libraries(SeedPlan(1, determinism=Determinism.WARN), "init")


def test_determinism_coercion_and_unknown_phase() -> None:
    assert (
        Determinism.coerce(True) is Determinism.WARN
        and Determinism.coerce(False) is Determinism.OFF
    )
    assert Determinism.coerce("strict") is Determinism.STRICT
    with pytest.raises(ValueError, match="determinism"):
        Determinism.coerce("loose")
    with pytest.raises(ValueError, match="phase"):
        seed_libraries(SeedPlan(1), "later")


def test_provenance_record_keys() -> None:
    rec = SeedPlan(master=4, split=5, data_rank=1, overrides=(("mask", 2),)).provenance()
    assert {
        "master",
        "split",
        "rule_version",
        "formula",
        "writer_rank",
        "data_rank",
        "streams",
        "overrides",
        "uncontrolled",
        "determinism",
    } <= set(rec)
    assert set(rec["streams"]) == {s.value for s in SeedStream}
    assert set(rec["streams"]["mask"]) >= {"root_seed", "root", "rank_class", "scope_keys"}
    assert rec["streams"]["mask"]["root_seed"] == 2 and rec["overrides"] == {"mask": 2}
    assert {"mode", "cublas_workspace_config", "device_family"} == set(rec["determinism"])
    assert all(set(u) == {"site", "reason"} for u in rec["uncontrolled"]) and rec["uncontrolled"]


def test_every_stream_has_a_spec_in_a_cold_process() -> None:
    code = (
        "from spectramr.core.seed_streams import SeedStream, STREAM_SPECS;"
        "print(sorted(s.value for s in SeedStream) == sorted(s.value for s in STREAM_SPECS))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_b2_streams_are_pinned_and_migrated() -> None:
    plan = SeedPlan(master=42)
    assert plan.stream("data_queue", "pass", 0) == 8271430904607985051
    assert plan.stream("data_queue", "fill", 0) == 5188167708972057047
    assert plan.stream("data_loader", "train") == 1211201124085708336
    assert plan.stream("mask", "cascade") == 7353740630793902875
    assert plan.stream("flow_synthetic", "train", 0) == 4512452314546752384
    migrated = {s.value for s in STREAM_SPECS if STREAM_SPECS[s].migrated}
    assert {"split", "flow_synthetic", "mask", "data_loader", "data_worker", "data_queue"} <= migrated
    assert SEED_RULE_VERSION.startswith("1.b")


def test_a_fixed_stream_keeps_its_default_until_pinned() -> None:
    assert SeedPlan(master=1).provenance()["streams"]["flow_synthetic"]["root_seed"] == 0
    assert SeedPlan(master=1, split=7).provenance()["streams"]["flow_synthetic"]["root_seed"] == 0
    pinned = SeedPlan(master=1, overrides=(("flow_synthetic", 5),))
    assert pinned.provenance()["streams"]["flow_synthetic"]["root_seed"] == 5


def test_the_split_root_reproduces_the_legacy_shuffle_at_42() -> None:
    legacy = list(range(20))
    random.Random(42).shuffle(legacy)
    planned = list(range(20))
    random.Random(SeedPlan(master=9).split_seed()).shuffle(planned)
    assert planned == legacy == [19, 5, 14, 4, 9, 13, 15, 18, 6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3]
    other = list(range(20))
    random.Random(SeedPlan(master=9, split=43).split_seed()).shuffle(other)
    assert other != legacy


def test_the_unscoped_split_seed_is_the_split_root() -> None:
    assert SeedPlan(master=9).split_seed() == 42
    assert SeedPlan(master=9, split=7).split_seed() == 7


def test_a_split_override_changes_the_unscoped_split_seed() -> None:
    assert SeedPlan(master=9, overrides=(("split", 5),)).split_seed() == 5


def test_a_split_override_roots_the_scoped_split_seed_too() -> None:
    plan = SeedPlan(master=9, overrides=(("split", 5),))
    assert plan.split_seed("few_shot", "kspace") == seeding.derive_seed(5, "split_draw", ("few_shot", "kspace"))


def test_two_split_scopes_draw_different_seeds() -> None:
    plan = SeedPlan(master=9)
    few_shot, partition = plan.split_seed("few_shot", "kspace"), plan.split_seed("partition", "kspace")
    assert few_shot != partition != plan.split_seed("few_shot", "nifti_paired")
    assert few_shot == seeding.derive_seed(42, "split_draw", ("few_shot", "kspace"))


def test_the_same_plan_draws_the_same_split_seed() -> None:
    assert SeedPlan(master=9).split_seed("few_shot", "kspace") == SeedPlan(master=9).split_seed(
        "few_shot", "kspace"
    )


def test_the_split_seed_ignores_the_master_and_the_data_rank() -> None:
    base = SeedPlan(master=9)
    for other in (SeedPlan(master=10), SeedPlan(master=9, data_rank=3)):
        assert other.split_seed() == base.split_seed()
        assert other.split_seed("few_shot", "kspace") == base.split_seed("few_shot", "kspace")
    assert SeedPlan(master=9, split=43).split_seed("few_shot", "kspace") != base.split_seed(
        "few_shot", "kspace"
    )


def test_a_partial_split_scope_raises() -> None:
    with pytest.raises(ValueError, match="split_draw"):
        SeedPlan(master=9).split_seed("few_shot")


def test_the_split_draw_stream_is_stamped() -> None:
    stamped = SeedPlan(master=9, split=7).provenance()["streams"]["split_draw"]
    assert stamped == {
        "root_seed": 7,
        "root": "split",
        "rank_class": "shared",
        "scope_keys": ["purpose", "dataset"],
        "migrated": True,
    }


def test_partition_seed_is_the_partition_split_seed_and_shared_across_ranks() -> None:
    plan = SeedPlan(master=9)
    assert plan.partition_seed("kspace") == plan.split_seed("partition", "kspace")
    assert plan.partition_seed("kspace") != plan.partition_seed("nifti_paired")
    assert SeedPlan(master=9, data_rank=3).partition_seed("kspace") == plan.partition_seed("kspace")


def test_run_seed_is_the_installed_plans_master_and_raises_without_one(monkeypatch) -> None:
    from spectramr.core import seeding

    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=41))
    assert seeding.run_seed() == 41
    monkeypatch.setattr(seeding, "_ACTIVE", None)
    with pytest.raises(RuntimeError, match="no SeedPlan"):
        seeding.run_seed()


def test_stream_bits_reduces_the_stream_and_keeps_its_scope() -> None:
    plan = SeedPlan(master=9)
    full = plan.stream("mask", "a")
    assert plan.stream_bits("mask", "a", bits=31) == full % 2**31
    assert plan.stream_bits("mask", "a") == full % 2**32
    assert plan.stream_bits("mask", "b") != plan.stream_bits("mask", "a")


def test_data_sample_root_is_the_plans_data_sample_root() -> None:
    class _Run:
        seed = 17
        seeds = RunSeedsSchema()

    class _Settings:
        run = _Run()

    assert seeding.data_sample_root(_Settings()) == SeedPlan(master=17).root_seed("data_sample")


def test_from_settings_without_a_training_block_takes_the_schema_default() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    class _Run:
        seed = 3
        seeds = RunSeedsSchema()

    class _Settings:
        run = _Run()

    default = TrainingStrategyConfigSchema.model_fields["deterministic"].default
    assert SeedPlan.from_settings(_Settings()).determinism is default


def _blake2b_reference(root: int, name: str, scope: tuple[int | str, ...]) -> int:
    import hashlib

    def enc(item: int | str) -> bytes:
        tag, payload = (b"i", str(item).encode()) if isinstance(item, int) else (b"s", item.encode())
        return tag + len(payload).to_bytes(8, "big") + payload

    h = hashlib.blake2b(digest_size=8, person=b"spectramr-seed")
    for item in (seeding.SEED_FORMULA, root, name, *scope):
        h.update(enc(item))
    return int.from_bytes(h.digest(), "big") >> 1


@pytest.mark.parametrize(
    ("root", "scope"),
    [(0, ("a|b",)), (2**40, (3, "q")), (-5, (0,)), (2**70, ()), (1, (-(2**70), "é"))],
)
def test_derive_seed_is_bitwise_the_python_blake2b_formula(root, scope) -> None:
    assert seed_hash.stream_hash(root, "data_sample", scope) == _blake2b_reference(root, "data_sample", scope)


def test_hash_fires_in_spectramr_io(monkeypatch) -> None:
    calls = []
    real = seed_hash._IO.derive_seed
    monkeypatch.setattr(seed_hash, "_IO", type("S", (), {"derive_seed": staticmethod(lambda *a: calls.append(a) or real(*a))}))
    SeedPlan(master=3).stream("mask", "x")
    assert len(calls) == 1


@pytest.mark.parametrize("n", [0, 1, 7, 1000, 100_000])
@pytest.mark.parametrize("seed", [0, 42, 2**40 + 3])
def test_seeded_randperm_is_bitwise_torch_randperm(n, seed) -> None:
    import torch

    want = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    assert torch.equal(seeding.seeded_randperm(n, seed), want)


def test_every_exported_name_resolves():
    assert len(set(seeding.__all__)) == len(seeding.__all__)
    assert all(hasattr(seeding, name) for name in seeding.__all__)

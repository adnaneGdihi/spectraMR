"""The pipeline-owned streams (model init, data shard, theta prior) are declared, shared and seeded by the plan."""

from __future__ import annotations

import pytest

from spectramr.core.seed_streams import STREAM_SPECS, RankClass, Root, SeedStream
from spectramr.core.seeding import SeedPlan

_PIPELINE_STREAMS = {
    SeedStream.MODEL_INIT: (),
    SeedStream.THETA_PRIOR: ("iteration",),
    SeedStream.SAMPLER_ORDER: ("kind",),
}


@pytest.mark.parametrize("stream", sorted(_PIPELINE_STREAMS))
def test_stream_is_declared_migrated_master_rooted_and_rank_shared(stream) -> None:
    spec = STREAM_SPECS[stream]
    assert (spec.root, spec.rank, spec.scope) == (
        Root.MASTER,
        RankClass.SHARED,
        _PIPELINE_STREAMS[stream],
    )
    assert spec.migrated and spec.owner


_SCOPED = [(s, tuple(range(len(k)))) for s, k in _PIPELINE_STREAMS.items()]


@pytest.mark.parametrize(("stream", "scope"), _SCOPED)
def test_stream_follows_the_master_and_ignores_the_data_rank(stream, scope) -> None:
    base = SeedPlan(master=4).stream(stream, *scope)
    assert SeedPlan(master=4, data_rank=2).stream(stream, *scope) == base
    assert SeedPlan(master=5).stream(stream, *scope) != base


def test_a_wrong_scope_length_raises() -> None:
    with pytest.raises(ValueError, match="takes scope"):
        SeedPlan(master=0).stream(SeedStream.MODEL_INIT, "extra")


def test_each_sampler_kind_draws_its_own_order() -> None:
    from spectramr.core.seed_streams import SAMPLER_KIND_RESUMABLE, SAMPLER_KIND_VOLUME

    plan = SeedPlan(master=3)
    assert plan.stream(SeedStream.SAMPLER_ORDER, SAMPLER_KIND_RESUMABLE) != plan.stream(
        SeedStream.SAMPLER_ORDER, SAMPLER_KIND_VOLUME
    )


def test_the_stress_test_seed_is_the_master_seed():
    from spectramr.core.seed_streams import SEED_FIELD_BINDINGS

    assert SEED_FIELD_BINDINGS["StressSpecSchema.seed"] == "master"

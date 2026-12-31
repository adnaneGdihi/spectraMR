"""Per-rank, checkpointed random streams for the self-supervised strategies (#2762)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.core import data_rank, seeding
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.strategies import rng_streams
from spectramr.infrastructure.training.strategies.rng_streams import (
    generator_states,
    host_seeds,
    restore_generator_states,
)


def _config(seed: int = 7, **seeds: int) -> SeedPlan:
    """The run's plan; the helpers below install it, as the pipeline does once per run."""
    return SeedPlan(master=seed, split=seeds.get("split", 42))


def strategy_generator(plan: SeedPlan, *args, **kwargs) -> torch.Generator:
    seeding._ACTIVE = plan
    return rng_streams.strategy_generator(*args, **kwargs)


def validation_generator(plan: SeedPlan, *args, **kwargs) -> torch.Generator:
    seeding._ACTIVE = plan
    return rng_streams.validation_generator(*args, **kwargs)


def _on_rank(monkeypatch: pytest.MonkeyPatch, rank: int | None) -> None:
    monkeypatch.setattr(data_rank, "distributed_rank", lambda: rank)


def _draws(generator: torch.Generator, n: int = 8) -> torch.Tensor:
    return torch.randint(0, 1 << 30, (n,), generator=generator)


_GOLDEN_RESUME = [108075191, 605434864, 215634068]


def _stream(plan: SeedPlan, rank: int, component: str = "ssdu") -> torch.Generator:
    return SeedPlan(master=plan.master, split=plan.split, data_rank=rank).generator(
        "strategy_rng", component
    )


def test_the_stream_is_the_plans_strategy_rng_stream(monkeypatch) -> None:
    _on_rank(monkeypatch, None)
    drawn = _draws(strategy_generator(_config(7), "strategy_rng", "ssdu"))
    assert torch.equal(drawn, _draws(_stream(_config(7), 0)))


def test_the_stream_follows_run_seed_and_component(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    base = _draws(strategy_generator(_config(7), "strategy_rng", "ssdu"))
    assert not torch.equal(base, _draws(strategy_generator(_config(8), "strategy_rng", "ssdu")))
    assert not torch.equal(base, _draws(strategy_generator(_config(7), "strategy_rng", "levy")))


def test_a_split_stream_follows_the_split_root_not_run_seed(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    one = _draws(strategy_generator(_config(7), "strategy_split", "ssdu"))
    assert torch.equal(one, _draws(strategy_generator(_config(99), "strategy_split", "ssdu")))
    other = strategy_generator(_config(7, split=5), "strategy_split", "ssdu")
    assert not torch.equal(one, _draws(other))
    legacy = strategy_generator(_config(7), "strategy_split", "ssdu", split_root=5)
    assert torch.equal(_draws(legacy), _draws(strategy_generator(_config(7, split=5), "strategy_split", "ssdu")))


def test_two_ranks_draw_different_streams(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    rank0 = _draws(strategy_generator(_config(), "strategy_rng", "ssdu"))
    _on_rank(monkeypatch, 1)
    rank1 = _draws(strategy_generator(_config(), "strategy_rng", "ssdu"))
    assert not torch.equal(rank0, rank1)


def test_validation_draws_are_fixed_per_batch_and_component(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    first = _draws(validation_generator(_config(), "dino", 3))
    assert torch.equal(first, _draws(validation_generator(_config(99), "dino", 3)))
    assert not torch.equal(first, _draws(validation_generator(_config(), "dino", 4)))
    assert not torch.equal(first, _draws(validation_generator(_config(), "masked", 3)))


def test_rank_zero_resumes_its_saved_stream_exactly(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    saved = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    _draws(saved._rng)  # advance past the start
    states = generator_states(saved, ("_rng",))
    expected = _draws(saved._rng)

    resumed = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    restore_generator_states(resumed, states)
    assert torch.equal(_draws(resumed._rng), expected)


def test_another_rank_continues_neither_replaying_nor_copying(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    saved = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    _draws(saved._rng)
    states = generator_states(saved, ("_rng",))
    rank0_next = _draws(saved._rng)

    _on_rank(monkeypatch, 1)
    replay = _draws(strategy_generator(_config(3), "strategy_rng", "ssdu"))
    first = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    restore_generator_states(first, states)
    second = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    restore_generator_states(second, states)
    continued = _draws(first._rng)
    assert not torch.equal(continued, rank0_next)
    assert not torch.equal(continued, replay)
    assert torch.equal(continued, _draws(second._rng)), "the continuation is deterministic"


def test_the_resumed_continuation_is_pinned(monkeypatch) -> None:
    """Golden: rank 1's continuation of a rank-0 state under stream_resume (B4)."""
    _on_rank(monkeypatch, 0)
    saved = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    states = generator_states(saved, ("_rng",))
    _on_rank(monkeypatch, 1)
    owner = SimpleNamespace(_rng=strategy_generator(_config(3), "strategy_rng", "ssdu"))
    restore_generator_states(owner, states)
    assert _draws(owner._rng, 3).tolist() == _GOLDEN_RESUME


def test_an_old_checkpoint_leaves_the_fresh_stream(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    owner = SimpleNamespace(_rng=strategy_generator(_config(5), "strategy_rng", "ssdu"))
    fresh = _draws(strategy_generator(_config(5), "strategy_rng", "ssdu"))
    restore_generator_states(owner, None)
    restore_generator_states(owner, {})
    assert torch.equal(_draws(owner._rng), fresh)


def test_a_stream_the_owner_lacks_is_refused(monkeypatch) -> None:
    _on_rank(monkeypatch, 0)
    states = {"_other": torch.Generator().get_state()}
    with pytest.raises(ValueError, match="_other"):
        restore_generator_states(SimpleNamespace(_rng=torch.Generator()), states)


def test_model_parallel_peers_share_their_replicas_stream(monkeypatch) -> None:
    """Under a mesh, global ranks 0 and 1 (tensor peers of dp replica 0) draw alike."""
    from spectramr.core.parallel_groups import DPLayout, activate_dp_layout, reset_dp_layout

    draws = []
    try:
        for global_rank, dp in ((0, 0), (1, 0), (2, 1)):
            _on_rank(monkeypatch, global_rank)
            activate_dp_layout(
                DPLayout(
                    rank=dp,
                    world_size=2,
                    group=None,
                    src_rank=0,
                    writer=True,
                    dim_names=("dp_shard", "tp"),
                    shape=(2, 2),
                )
            )
            draws.append(_draws(strategy_generator(_config(), "strategy_rng", "ssdu")))
    finally:
        reset_dp_layout()
    assert torch.equal(draws[0], draws[1]), "tensor peers of one replica must draw alike"
    assert not torch.equal(draws[0], draws[2]), "data replicas must still differ"


def _sample_generators(batch: dict, rows: int) -> list[torch.Generator]:
    seeding._ACTIVE = _config()
    return rng_streams.validation_sample_generators("ssdu", batch, rows, 5)


def test_a_samples_validation_generator_ignores_batch_size_and_position() -> None:
    four = _sample_generators({"file_id": ["a", "b", "c", "d"], "slice_index": [3, 4, 5, 6]}, 4)
    alone = _sample_generators({"file_id": ["c"], "slice_index": torch.tensor([5])}, 1)
    reordered = _sample_generators({"file_id": ["d", "c"], "slice_index": [6, 5]}, 2)
    other = _sample_generators({"file_id": ["c"], "slice_index": [6]}, 1)
    first, second, third, fourth = (_draws(g) for g in (four[2], alone[0], reordered[1], other[0]))
    assert torch.equal(first, second) and torch.equal(first, third)
    assert not torch.equal(first, fourth)


@pytest.mark.parametrize("batch", [{}, {"file_id": ["a"]}, {"slice_index": [1]}, None])
def test_a_validation_batch_without_sample_identity_is_refused(batch) -> None:
    with pytest.raises(ValueError, match=r"file_id|slice_index"):
        _sample_generators(batch, 1)


def test_whole_volumes_need_no_slice_index_and_key_each_plane() -> None:
    both = [_draws(g) for g in _sample_generators({"file_id": ["a", "b"]}, 6)]
    alone = [_draws(g) for g in _sample_generators({"file_id": ["b"], "slice_index": [0]}, 3)]
    assert all(torch.equal(x, y) for x, y in zip(both[3:], alone, strict=True))
    assert len({tuple(x.flatten().tolist()) for x in both}) == 6
    with pytest.raises(ValueError, match="slice_index"):
        _sample_generators({"file_id": ["a", "b"]}, 2)


def test_validation_identity_that_does_not_divide_the_rows_is_refused() -> None:
    with pytest.raises(ValueError, match="row"):
        _sample_generators({"file_id": ["a", "b"], "slice_index": [1, 2]}, 3)


def test_the_split_and_noise_streams_of_one_sample_differ(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", _config())
    batch = {"file_id": ["a"], "slice_index": [3]}
    split = rng_streams.validation_sample_generators("ssdu", batch, 1, 5)[0]
    noise = rng_streams.validation_sample_generators("ssdu_noise", batch, 1, 5)[0]
    assert not torch.equal(_draws(split), _draws(noise))


def test_stacked_sample_draws_stack_rows_on_axis_one() -> None:
    gens = [torch.Generator().manual_seed(s) for s in (1, 2)]
    out = rng_streams.stacked_sample_draws(torch.randn, gens, 2, (2, 3))
    assert out.shape == (2, 2, 3)
    assert torch.equal(out[:, 1], torch.randn((2, 3), generator=torch.Generator().manual_seed(2)))
    with pytest.raises(ValueError, match="one generator per sample"):
        rng_streams.stacked_sample_draws(torch.randn, gens, 3, (2,))


def test_host_seeds_are_the_generators_own_draw() -> None:
    drawn, expected = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    want = [int(s) for s in torch.randint(0, 2**31 - 1, (4,), generator=expected)]
    assert host_seeds(4, drawn) == want
    assert torch.equal(drawn.get_state(), expected.get_state())

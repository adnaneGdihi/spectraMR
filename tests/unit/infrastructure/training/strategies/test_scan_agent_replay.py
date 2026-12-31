"""The mapper's replay gives the new batch first and keeps the last ``size``."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.scan_agent_replay import MapperReplay


def test_one_update_reads_the_new_batch_and_draws_nothing() -> None:
    gen = torch.Generator().manual_seed(0)
    state = gen.get_state()
    assert MapperReplay(1).take(("a",), 1, gen) == [("a",)]
    assert torch.equal(gen.get_state(), state)


def test_updates_draw_from_the_batches_kept() -> None:
    replay, gen = MapperReplay(2), torch.Generator().manual_seed(0)
    for name in "abc":
        taken = replay.take((name,), 20, gen)
    assert len(taken) == 20 and taken[0] == ("c",)
    assert {t[0] for t in taken} == {"b", "c"}

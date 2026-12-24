"""``data_rank`` is the one rank resolver for random streams."""

from __future__ import annotations

from spectramr.core import data_rank as module
from spectramr.core.parallel_groups import DPLayout, activate_dp_layout, reset_dp_layout


def test_outside_a_launch_the_rank_is_zero(monkeypatch) -> None:
    monkeypatch.setattr(module, "distributed_rank", lambda: None)
    assert module.data_rank() == 0


def test_the_launcher_rank_is_read_before_the_process_group_exists(monkeypatch) -> None:
    monkeypatch.setattr(module, "distributed_rank", lambda: 3)
    assert module.data_rank() == 3


def test_a_mesh_keys_the_rank_by_data_parallel_index(monkeypatch) -> None:
    monkeypatch.setattr(module, "distributed_rank", lambda: 1)
    layout = DPLayout(0, 2, None, 0, True, ("dp_shard", "tp"), (2, 2))
    activate_dp_layout(layout)
    try:
        assert module.data_rank() == 0
    finally:
        reset_dp_layout()

"""Blocks survive their encoding, and the names agree with what the batch serves."""

from itertools import pairwise

import pytest
import torch

from spectramr.core.scan_blocks import BLOCKS, DIRECTIONS, block_order, instances_of


def test_every_encoding_is_undone_by_its_decoding():
    for name, row in BLOCKS.items():
        shape = (2, 1, row.channels, 4, 4) if row.kind == "image" else (2, 1, row.channels)
        value = 0.1 + torch.rand(shape, dtype=torch.float64)
        if name == "object":
            value = value * torch.tensor([1000.0, 100.0, 1.0, 1e-3])[:, None, None]
        torch.testing.assert_close(row.decode(row.encode(value)), value)


def test_a_session_has_one_object_and_a_scan_block_for_each_scan():
    assert instances_of(["scan", "object"], 2) == [("object", 0), ("scan", 0), ("scan", 1)]
    with pytest.raises(ValueError, match="blocks"):
        instances_of(["brain"], 1)


def _contexts(direction: str, asked: str, draws: int = 400) -> set[frozenset[str]]:
    """The blocks that were read before the first scan of ``asked``, over many orders."""
    instances, gen = instances_of(list(BLOCKS), 3), torch.Generator().manual_seed(0)
    found = set()
    for _ in range(draws):
        order = block_order(direction, instances, gen)
        found.add(frozenset(n for n, _ in order[: min(i for i, o in enumerate(order) if o[0] == asked)]))
    return found


@pytest.mark.parametrize(
    ("direction", "asked", "given"),
    [
        ("mapping", "object", {"scan", "settings"}),
        ("mapping", "object", {"scan", "settings", "coils"}),
        ("backward", "settings", {"scan"}),
        ("backward", "faults", {"scan", "settings", "motion"}),
        ("backward", "clean", {"scan"}),
    ],
)
def test_every_question_that_is_asked_of_a_measured_session_is_trained(direction, asked, given):
    assert frozenset(given) in _contexts(direction, asked)


def test_the_next_scan_is_read_after_the_settings_and_scans_before_it_only():
    order = block_order("session", instances_of(list(BLOCKS), 3))
    assert order[:6] == [(n, i) for i in range(3) for n in ("settings", "scan")]


def test_a_block_is_answered_for_all_scans_at_once():
    for name in set(DIRECTIONS) - {"random", "session"}:
        order = [n for n, _ in block_order(name, instances_of(list(BLOCKS), 3))]
        assert sum(a != b for a, b in pairwise(order)) == len(BLOCKS) - 1

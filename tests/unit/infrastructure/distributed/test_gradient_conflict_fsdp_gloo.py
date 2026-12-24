"""Gradient-conflict recorder under two-rank FSDP2 on CPU gloo, every rank measuring.

Each extra ``autograd.grad`` re-gathers the units it reaches on every rank (paired) and
reduce-scatters nothing; the real step is unchanged. Harness: ``_gradient_conflict_parity``.
"""

from __future__ import annotations

import pytest
import torch

from tests.unit.infrastructure.distributed import _gradient_conflict_parity as parity

pytestmark = pytest.mark.unit

_FSDP = {"backend": "fsdp", "dist": "gloo"}
VARIANTS = {
    f"{sharding}_accum{accum}": ({**_FSDP, "sharding": sharding}, accum)
    for sharding in ("full_shard", "shard_grad_op", "no_shard")
    for accum in (1, 2)
}
# Unit "2" is the middle conv, its own FSDP2 unit: the scope maps through its leaves only.
VARIANTS["full_shard_scope_module"] = ({**_FSDP, "sharding": "full_shard", "scope": "module",
                                        "module": "2"}, 1)  # fmt: skip


def _run(name: str, variant: dict, accum: int, tmp_path_factory):
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    return parity.run(variant, accum, str(tmp_path_factory.mktemp(name)))


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def result(request, tmp_path_factory):
    return _run(request.param, *VARIANTS[request.param], tmp_path_factory)


def test_armed_steps_leave_the_weights_bit_identical(result) -> None:
    parity.assert_bit_identical(result)


def test_rows_are_written_once_by_rank_zero(result) -> None:
    parity.assert_rank0_rows(result)


def test_rows_match_a_single_process_reference(result) -> None:
    parity.assert_matches_the_reference(result)


def test_the_extra_backwards_reduce_nothing(result) -> None:
    parity.assert_no_reduction_inside_the_recorder(result)


def test_a_term_mismatch_raises_on_both_ranks(tmp_path_factory) -> None:
    variant = {**_FSDP, "sharding": "full_shard", "plant": "term_mismatch"}
    parity.assert_every_rank_raised(
        _run("term_mismatch", variant, 1, tmp_path_factory), "ranks disagree on the terms"
    )


def test_a_failure_before_the_extra_backwards_raises_on_both(tmp_path_factory) -> None:
    variant = {**_FSDP, "sharding": "full_shard", "plant": "raise_before_backward"}
    result = _run("raise_before_backward", variant, 1, tmp_path_factory)
    parity.assert_every_rank_raised(result, "rank 1 failed", "planted failure inside")


def test_a_failure_among_the_extra_backwards_still_stops_both(tmp_path_factory) -> None:
    """Rank 0 is inside an all-gather when rank 1 fails, so the consensus cannot pair: each
    stops on the transport's error (gloo: peer closed or timeout; NCCL: the watchdog)."""
    variant = {**_FSDP, "sharding": "full_shard", "plant": "raise_in_backward"}
    parity.assert_every_rank_raised(_run("raise_in_backward", variant, 1, tmp_path_factory), "")


def test_a_sum_mismatch_beside_a_nan_loss_raises_on_both(tmp_path_factory) -> None:
    """Rank 1's NaN loss skips its own sum check; rank 0's mismatch still stops it."""
    variant = {**_FSDP, "sharding": "full_shard", "plant": "sum_mismatch"}
    result = _run("sum_mismatch", variant, 1, tmp_path_factory)
    parity.assert_every_rank_raised(result, "its reported weighted terms sum to", "rank 0 failed")


def test_off_graph_shards_as_inputs_raise_on_both_ranks(tmp_path_factory) -> None:
    variant = {**_FSDP, "sharding": "full_shard", "plant": "off_graph"}
    parity.assert_every_rank_raised(
        _run("off_graph", variant, 1, tmp_path_factory), "are not leaves of the loss graph"
    )

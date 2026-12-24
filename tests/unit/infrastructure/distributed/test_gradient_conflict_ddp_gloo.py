"""Gradient-conflict recorder under two-rank DDP on CPU gloo: the step it observes is unchanged.

The CPU sanity half of the parity plan; DeepSpeed ZeRO-2 and NCCL DDP run in
``test_gradient_conflict_parallel_gpu.py`` on the cluster. Harness: ``_gradient_conflict_parity``.
"""

from __future__ import annotations

import pytest
import torch

from tests.unit.infrastructure.distributed import _gradient_conflict_parity as parity

pytestmark = pytest.mark.unit

VARIANTS = {
    "ddp_accum1": ({"backend": "ddp", "dist": "gloo"}, 1),
    "ddp_accum2": ({"backend": "ddp", "dist": "gloo"}, 2),
    "ddp_bucket_view": ({"backend": "ddp", "dist": "gloo", "gradient_as_bucket_view": True}, 1),
    "ddp_find_unused": ({"backend": "ddp", "dist": "gloo", "find_unused_parameters": True}, 1),
}


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def result(request, tmp_path_factory):
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    variant, accum = VARIANTS[request.param]
    return parity.run(variant, accum, str(tmp_path_factory.mktemp(request.param)))


def test_armed_steps_leave_the_weights_bit_identical(result) -> None:
    parity.assert_bit_identical(result)


def test_rows_are_written_once_by_rank_zero(result) -> None:
    parity.assert_rank0_rows(result)


def test_rows_match_a_single_process_reference(result) -> None:
    parity.assert_matches_the_reference(result)


def test_a_failure_in_one_ranks_measurement_raises_on_both(tmp_path_factory) -> None:
    """DDP runs no collective inside the extra backwards, so the consensus pairs cleanly."""
    variant = {"backend": "ddp", "dist": "gloo", "plant": "raise_in_backward"}
    result = parity.run(variant, 1, str(tmp_path_factory.mktemp("raise_in_backward")))
    parity.assert_every_rank_raised(result, "rank 1 failed", "planted failure inside")


def test_static_graph_is_refused_before_it_can_diverge(tmp_path) -> None:
    """Armed static_graph ranks drift apart by about one Adam step per step (#4046)."""
    from spectramr.infrastructure.training.gradient_conflict import GradientConflict
    from spectramr.infrastructure.training.gradient_conflict_admissibility import REASONS

    cfg = parity.settings({"backend": "ddp", "static_graph": True})
    with pytest.raises(RuntimeError, match="refused") as exc:
        GradientConflict(tmp_path, 1, config=cfg)
    assert REASONS["ddp_static_graph"] in str(exc.value)

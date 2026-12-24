"""SPEC-LIFECYCLE-001 C4: the standalone ``mode_connectivity`` operation."""

import pytest

from spectramr.config.schemas.checkpoint_ops.consolidation import (
    BarrierSchema,
    ModeConnectivitySchema,
    SelectionSchema,
)
from spectramr.infrastructure.checkpoint_ops import mode_connectivity as p
from spectramr.infrastructure.optimization.mode_connectivity import BarrierRefusedError

from ._consolidation_support import batches, context, fine_tuned, mlp, pretrained, run_state


def _ctx(a, b, *, max_relative=0.1):
    cfg = ModeConnectivitySchema(
        barrier=BarrierSchema(grid_points=5, max_relative=max_relative),
        selection=SelectionSchema(metric="mse"),
    )
    return context([run_state(a), run_state(b)], cfg, {"val": batches()}, mlp(9))


def test_two_independently_initialised_mlps_are_refused():
    with pytest.raises(BarrierRefusedError):
        p.ModeConnectivity().run(_ctx(pretrained(0), pretrained(1)))


def test_two_fine_tunes_from_one_init_pass_and_stamp_the_curve():
    root = pretrained(0)
    result = p.ModeConnectivity().run(_ctx(fine_tuned(root, 1), fine_tuned(root, 2)))
    assert result.report.refused is False
    assert result.report.threshold == 0.1
    assert len(result.state["ops"]["mode_connectivity"]["curve"]) == 5

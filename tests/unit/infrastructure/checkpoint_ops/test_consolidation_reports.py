"""SPEC-LIFECYCLE-001 C2-C4, F5: the operation report models are frozen and closed."""

import pytest
from pydantic import ValidationError

from spectramr.infrastructure.checkpoint_ops import consolidation_reports as r
from spectramr.infrastructure.optimization.norm_statistics import NormStatReport


def test_reports_are_frozen_and_forbid_extras():
    report = r.AveragingReport(
        ingredients=("a",),
        barrier=None,
        norm_stats=NormStatReport(applicable=False, n_modules=0, n_batches=0),
        score=0.5,
        weight_checksum="c",
    )
    assert report.scored_by == "inference_forward"
    with pytest.raises(ValidationError):
        report.score = 1.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        r.BarrierReport(barrier=0.0, relative=0.0, curve=(), threshold=0.1, refused=False, extra=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        r.FisherReport(num_samples=0, released_part_used="ema", n_params=1, trace=0.0)

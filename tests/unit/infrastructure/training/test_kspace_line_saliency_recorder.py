"""The line saliency fires on the production path: run_test_pass -> validation_step -> recorder.

A bare ``ReconstructionTrainingStrategy`` runs its real ``validation_step`` hook,
``_validation_forward`` and ``_metric_transform_views`` (``_saliency_recon_harness``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from tests.unit.infrastructure.training import _saliency_recon_harness as h
from tests.unit.infrastructure.training._saliency_recon_harness import stub_scoring  # noqa: F401

# The scoring half of the mixin is stubbed for every test here (it needs metric services).
pytestmark = pytest.mark.usefixtures("stub_scoring")


@pytest.mark.parametrize("axis", [-1, -2])
def test_the_test_pass_writes_one_row_per_line_through_the_strategy(
    tmp_path: Path, axis: int
) -> None:
    from spectramr.pipelines.test_pass import run_test_pass
    from spectramr.pipelines.test_pass_saliency import LINE_SALIENCY_CSV

    config = h.config(axis, max_slices=2, chunk=3)
    strategy = h.strategy(config)
    batch = h.batch(axis)
    pipeline = SimpleNamespace(data_loaders={"test": object()})
    loop = h.Loop(strategy, batch)
    run_test_pass(loop, pipeline, strategy, config, tmp_path, iteration=1, weights="final")
    assert type(loop.staged).__name__ == "TrainingBatch"  # the loop's shape, not a dict
    assert getattr(strategy, "_test_line_saliency", None) is None
    with (tmp_path / "test" / LINE_SALIENCY_CSV).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * 8
    assert {r["case_id"] for r in rows} == {"s1/3", "s2/4"}
    first = [r for r in rows if r["slice"] == "0"]
    assert [int(r["acquired"]) for r in first] == [1, 0, 1, 0, 1, 1, 0, 0]
    assert {r["mode"] for r in first} == {"drop", "add"}
    expected = h.direct_errors(batch, axis)
    got = torch.tensor([float(r["perturbed_error"]) for r in first], dtype=torch.float64)
    torch.testing.assert_close(got, expected.double(), rtol=1e-4, atol=1e-6)
    for r in first:
        delta = float(r["perturbed_error"]) - float(r["baseline_error"])
        assert float(r["delta"]) == pytest.approx(delta)
        assert float(r["saliency"]) == pytest.approx(delta if r["mode"] == "drop" else -delta)
    written = json.loads((tmp_path / "test_metrics.json").read_text())["kspace_line_saliency"]
    # Per slice 1 + ceil(8 / 3) calls, plus two once-per-run determinism calls.
    assert (written["n_slices"], written["forward_calls"]) == (2, 2 * 4 + 2)
    maps = batch["sensitivity_complex"]
    for seen in strategy.env.generator.maps_seen:
        assert torch.equal(seen, maps[:1].expand_as(seen)) or torch.equal(
            seen, maps[1:].expand_as(seen)
        )


def test_a_subclass_that_replaces_the_forward_loses_the_claim() -> None:
    class Own(ReconstructionTrainingStrategy):
        def _validation_forward(self, input_batch, batch_context, **kwargs):
            return input_batch

    class Same(ReconstructionTrainingStrategy):
        pass

    assert Same.kspace_line_saliency_forward == "single"
    assert Own.kspace_line_saliency_forward == "undeclared"

"""The summary row of one validation pass."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.pipelines.training.validation import summary
from spectramr.pipelines.training.validation.summary import summarise_validation


@pytest.mark.parametrize(("main_rank", "rows"), [(True, 1), (False, 0)])
def test_only_the_main_rank_writes_the_summary_row(tmp_path, monkeypatch, main_rank, rows) -> None:
    """PLANTED: --validate-only gives every rank the CSV path, so N ranks appended N equal rows."""
    monkeypatch.setattr(summary.RankUtility, "is_main_rank", lambda: main_rank)
    monkeypatch.setattr(summary, "_resolve_val_monitor", lambda pipeline, accum: (None, None))
    monkeypatch.setattr(summary, "null_space_alert_row", lambda *_: {})
    totals = {"val_loss": torch.tensor(0.5)}
    weights = {"val_loss": torch.tensor(1.0)}
    summarise_validation(
        pipeline=SimpleNamespace(config=None),
        strategy=SimpleNamespace(finalize_validation=dict),
        iteration=20,
        epoch=0,
        logging_service=None,
        tb_writer=None,
        csv_file=tmp_path / "training_metrics.csv",
        val_accum=totals,
        val_finite=weights,
        val_seen=weights,
        val_count=1,
        val_samples=1,
        batch_counts={"failed": 0, "succeeded": 1},
    )
    written = tmp_path / "validation_metrics.csv"
    assert (len(written.read_text().splitlines()) - 1 if written.exists() else 0) == rows


def test_the_row_counts_each_validated_item_once(tmp_path, monkeypatch) -> None:
    """PLANTED: the image capture and the held-out levels re-run the step, which was counted."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )
    from spectramr.models.generators.classical_recon import ClassicalRecon
    from spectramr.models.interfaces.bottleneck import held_out_scoring, scored_reconstruction

    monkeypatch.setattr(summary.RankUtility, "is_main_rank", lambda: True)
    monkeypatch.setattr(summary, "_resolve_val_monitor", lambda pipeline, accum: (None, None))
    monkeypatch.setattr(summary, "null_space_alert_row", lambda *_: {})
    model = ClassicalRecon(4, 2, method="cg_sense").eval()
    kspace = torch.randn(3, 4, 16, 16)
    given = {
        "mask": torch.ones(3, 1, 16, 16),
        "sensitivity_maps": torch.full((3, 2, 16, 16), 0.7 + 0j),
    }

    class _Strategy:
        validation_record = ReconstructionTrainingStrategy.validation_record
        finalize_validation = staticmethod(dict)
        env = SimpleNamespace(generator=model)

    with scored_reconstruction():
        model(kspace, **given)
    model(kspace, **given)  # the image capture's forward
    with held_out_scoring(), scored_reconstruction():
        model(kspace, **given)  # a held-out level
    totals, weights = {"val_loss": torch.tensor(0.5)}, {"val_loss": torch.tensor(1.0)}
    row = summarise_validation(
        SimpleNamespace(config=None),
        _Strategy(),
        20,
        0,
        None,
        None,
        tmp_path / "training_metrics.csv",
        totals,
        weights,
        weights,
        1,
        1,
        {"failed": 0, "succeeded": 1},
    )
    assert sum(v for k, v in row.items() if k.startswith("val_solver_status_")) == 3

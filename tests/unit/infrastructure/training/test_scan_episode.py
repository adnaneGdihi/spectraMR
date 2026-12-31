"""The table row an episode writes for a scan has the keys a stored session's row has."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.data.plane.datasets._scanner_twin_targets import Timing
from spectramr.infrastructure.physics.signal_models.contrast_formulas import formula_of
from spectramr.infrastructure.training.scan_episode import Episode, batch_of, protocol_row


def test_a_family_row_carries_its_inversion_time_and_family() -> None:
    timing = Timing(2000.0, 10.0, 400.0, 90.0, 1)
    plain = protocol_row(ScannerTwinProtocolSchema(tr_ms=2000, te_ms=10), timing, 0.0, 2)
    assert sorted(plain) == ["FA_deg", "TE_ms", "TR_ms", "b_s_per_mm2"]
    inverted = ScannerTwinProtocolSchema(
        family="inversion_recovery", tr_ms=2000, te_ms=10, ti_ms=400
    )
    row = protocol_row(inverted, timing, 0.0, 2)
    assert row["family"] == "inversion_recovery" and row["TI_ms"].tolist() == [400.0, 400.0]


def test_a_labelled_row_has_no_signal_formula() -> None:
    timing = Timing(4000.0, 15.0, 0.0, 90.0, 1)
    labelled = ScannerTwinProtocolSchema(tr_ms=4000, te_ms=15, asl="label")
    row = protocol_row(labelled, timing, 0.0, 1)
    assert row["asl"] == "label"
    with pytest.raises(ValueError, match="no signal formula"):
        formula_of(row)


def test_the_batch_averages_what_was_added_and_marks_what_was_had() -> None:
    episode = Episode.empty(
        [("train", "brain/healthy", 0)], ["p"], [True],
        contrasts=2, rows=2, coils=1, n=8, device=torch.device("cpu"),
    )  # fmt: skip
    episode.coils += 1
    episode.kspace[0, 0, 0, 4, 4] = 8.0
    episode.averages[0, 0], episode.noise[0, 0] = 4.0, 2.0
    seen: list[list[float]] = []

    def vectors(b: int, noise: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        seen.append(noise.tolist())
        return torch.zeros(2, 12)

    batch = batch_of(episode, 2, vectors, lambda count: [{"averages": c} for c in count.T])
    assert batch["present"].tolist() == [[1.0, 0.0]] and seen == [[1.0, 0.0]]
    assert batch["contrast_kspace"][0, 0, 0, 4, 4].real * batch["scale"][0] == pytest.approx(2.0)

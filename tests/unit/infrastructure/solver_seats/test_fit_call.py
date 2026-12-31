"""The audit's trial solve: once per distinct scan the records state."""

from __future__ import annotations

import json

import pytest
import torch

from tests.unit.infrastructure.solver_seats import _series

solvers = pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.infrastructure.solver_seats.fit_call import (  # noqa: E402
    fit_call_defects,
    fit_data_defects,
    manifest_scans,
)

FIT = ("asl_buxton", _series.asl_buxton)


def _arm(tmp_path, delays: list[list[float]]):
    """An arm over one record per entry of ``delays``."""
    given = _series.settings(_series.raw(tmp_path, FIT[0], FIT[1]()), tmp_path)
    path = tmp_path / "manifest.json"
    first = json.loads(path.read_text())[0]
    records = [
        first | {"subject_id": f"p{i}", "post_label_delay_ms": d} for i, d in enumerate(delays)
    ]
    path.write_text(json.dumps(records))
    return given


def _judge(given):
    params = given.model.model_kwargs["solver_params"]
    return fit_data_defects(given, solvers.solver_meta(FIT[0]), params, given.model.in_channels)


def test_one_solve_per_distinct_scan(tmp_path, monkeypatch) -> None:
    good = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    other = [d + 100 for d in good]
    given, seen, solve = _arm(tmp_path, [good, other, good]), [], solvers.solve

    def spy(*args, **kwargs):
        seen.append(kwargs["arrays"]["delay"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(solvers, "solve", spy)
    assert _judge(given) == []
    torch.testing.assert_close(torch.stack(seen), torch.tensor([good, other]) / 1000)


def test_planted_one_record_among_good_ones_is_named(tmp_path) -> None:
    good = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    [(key, text)] = _judge(_arm(tmp_path, [good, [1000.0] * 6, [1000.0] * 6]))
    assert "post_label_delay_ms" in key and "record 'p1' (2 such in all)" in text


def test_without_the_manifest_nothing_the_records_own_is_tried(tmp_path) -> None:
    given = _arm(tmp_path, [[1000.0] * 6])
    (tmp_path / "manifest.json").unlink()
    assert manifest_scans(given) == ([], []) and _judge(given) == []
    params = given.model.model_kwargs["solver_params"]
    assert fit_call_defects(given, solvers.solver_meta(FIT[0]), params, 6) == []


def test_planted_a_label_a_record_cannot_mean(tmp_path) -> None:
    [(_, text)] = manifest_scans(_arm(tmp_path, [[0.5, 1.0, 1.5, 2.0, 2.5, 3.0]]))[1]
    assert "state it in ms" in text

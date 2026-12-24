"""Line saliency refusals and failures never cost the test pass its scores."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.kspace_line_saliency_recorder import (
    KSpaceLineSaliencyRecorder,
)
from tests.unit.infrastructure.training import _saliency_recon_harness as h
from tests.unit.infrastructure.training._saliency_recon_harness import stub_scoring  # noqa: F401

# The scoring half of the mixin is stubbed for every test here (it needs metric services).
pytestmark = pytest.mark.usefixtures("stub_scoring")


def test_a_batch_refusal_is_recorded_after_the_test_scores_are_written(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from spectramr.pipelines.test_pass import run_test_pass

    config = h.config(-1)
    strategy = h.strategy(config)
    batch = h.batch(-1)
    del batch["kspace"]
    pipeline = SimpleNamespace(data_loaders={"test": object()})
    summary = run_test_pass(
        h.Loop(strategy, batch),
        pipeline,
        strategy,
        config,
        tmp_path,
        iteration=1,
        weights="final",
    )
    assert "fully sampled `kspace`" in summary["kspace_line_saliency"]["refused"]
    assert any(
        "saliency refused" in r.getMessage() and r.levelname == "ERROR" for r in caplog.records
    )
    written = json.loads((tmp_path / "test_metrics.json").read_text())
    assert written["metrics"]["val_psnr"] == 20.0 and "val_target_mean" in written["metrics"]
    assert "fully sampled" in written["kspace_line_saliency"]["refused"]
    assert (tmp_path / "final_eval.json").is_file()


def test_a_nondeterministic_forward_is_refused(tmp_path: Path) -> None:
    config = h.config(-1)
    strategy = h.strategy(config)

    class Noisy(h.MaskConditioned):
        def forward(self, x, kspace_measured=None, mask=None, sensitivity_maps=None):
            return super().forward(x, kspace_measured, mask, sensitivity_maps) + torch.randn(())

    strategy.env.generator = Noisy()
    batch = h.batch(-1)
    recorder = KSpaceLineSaliencyRecorder(pe_dim=-1, max_slices=2, line_stride=1, chunk=4)
    recorder.bind(strategy)
    strategy.validation_step(batch["input"], batch["target"], batch_data=batch)
    assert "two reconstructions" in recorder.refusal and recorder.forwards == 2
    assert recorder.rows == [] and recorder.done  # probing stopped at the refusal


def test_the_launch_refusal_raises_with_its_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    from spectramr.pipelines.test_pass_saliency import refuse_kspace_line_saliency_at_launch

    config = h.config(-1)
    sampler = SimpleNamespace(kspace_line_saliency_forward="sampler")
    with pytest.raises(ValueError, match="cold-diffusion k-space branch"):
        refuse_kspace_line_saliency_at_launch(
            config, sampler, is_sanity_check=False, validate_only=False
        )
    with pytest.raises(ValueError, match="sanity-check"):
        refuse_kspace_line_saliency_at_launch(
            config, sampler, is_sanity_check=True, validate_only=False
        )


def test_a_reference_from_another_acquisition_runs_drop_one_only(tmp_path: Path) -> None:
    from spectramr.pipelines.test_pass import run_test_pass
    from spectramr.pipelines.test_pass_saliency import LINE_SALIENCY_CSV

    config = h.config(-1, max_slices=1, chunk=8)
    strategy = h.strategy(config)
    batch = h.batch(-1)
    # The NEX average beside a one-repetition input (M4Raw phase_aligned_mean).
    g = torch.Generator().manual_seed(4)
    batch["kspace"] = batch["kspace"] + 0.3 * torch.randn(batch["kspace"].shape, generator=g)
    pipeline = SimpleNamespace(data_loaders={"test": object()})
    loop = h.Loop(strategy, batch)
    run_test_pass(loop, pipeline, strategy, config, tmp_path, iteration=1, weights="w")
    with (tmp_path / "test" / LINE_SALIENCY_CSV).open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["mode"] for r in rows} == {"drop", "skipped"}
    skipped = {r["skip_reason"] for r in rows if r["mode"] == "skipped"}
    assert skipped == {"addone_reference_mismatch"}
    assert all(r["perturbed_error"] for r in rows if r["mode"] == "drop")


@pytest.mark.parametrize(
    "error",
    [ValueError("a probe defect"), torch.OutOfMemoryError("CUDA out of memory")],
    ids=["ValueError", "OutOfMemoryError"],
)
def test_a_probe_that_raises_leaves_the_test_scores_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
    from spectramr.infrastructure.training import kspace_line_saliency_recorder as recorder
    from spectramr.pipelines.test_pass import run_test_pass

    pipeline = SimpleNamespace(data_loaders={"test": object()})
    off = h.config(-1)
    off.logging.diagnostics.kspace_line_saliency = KSpaceLineSaliencyConfigSchema()
    run_test_pass(
        h.Loop(h.strategy(off), h.batch(-1)),
        pipeline,
        h.strategy(off),
        off,
        tmp_path / "off",
        iteration=1,
        weights="w",
    )
    without = json.loads((tmp_path / "off" / "test_metrics.json").read_text())["metrics"]

    def broken(*_a: object, **_k: object) -> None:
        raise error

    monkeypatch.setattr(recorder, "probe_slice", broken)
    config = h.config(-1)
    strategy = h.strategy(config)
    summary = run_test_pass(
        h.Loop(strategy, h.batch(-1)),
        pipeline,
        strategy,
        config,
        tmp_path / "on",
        iteration=1,
        weights="w",
    )
    assert summary["metrics"] == without
    written = json.loads((tmp_path / "on" / "test_metrics.json").read_text())
    assert (tmp_path / "on" / "final_eval.json").is_file()
    assert written["metrics"] == without
    assert type(error).__name__ in written["kspace_line_saliency"]["refused"]
    assert getattr(strategy, "_test_line_saliency", None) is None

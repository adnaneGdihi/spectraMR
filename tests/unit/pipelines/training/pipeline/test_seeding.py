"""The run's seed is the installed plan's; the phases read it there, not from a PipelineRun copy."""

from __future__ import annotations

import dataclasses

from spectramr.pipelines.training.pipeline.state import PipelineRun


def test_pipeline_run_carries_no_seed_copy() -> None:
    assert "seed" not in {f.name for f in dataclasses.fields(PipelineRun)}


def test_the_phases_stamp_the_installed_plan_master(monkeypatch) -> None:
    from spectramr.core import seeding
    from spectramr.pipelines.training.pipeline import bootstrap_phase, environment, finalise, resume

    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=13))
    for module in (bootstrap_phase, environment, finalise, resume):
        assert module.run_seed() == 13

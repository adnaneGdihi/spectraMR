"""SPEC-LIFECYCLE-001 C2-C4, F5: the consolidation operations end to end on tiny MLPs."""

import dataclasses

import pytest
import torch

from spectramr.config.schemas.checkpoint_ops.consolidation import (
    BarrierSchema,
    SelectionSchema,
    SoupSchema,
    SwaSchema,
)
from spectramr.infrastructure.checkpoint_ops import soup, swa
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from spectramr.infrastructure.optimization.mode_connectivity import BarrierRefusedError
from tests.fixtures.manifest_stub import stub_manifest

from ._consolidation_support import batches, context, fine_tuned, mlp, pretrained, run_state


def _write_run(root, models):
    """A run directory whose step files hold ``models`` in order (step 10, 20, ...)."""
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    topology = {"world_size": 1, "parallel_strategy": "none"}
    for i, model in enumerate(models, start=1):
        meta = build_meta(
            role="step",
            reason="periodic",
            epoch=i,
            step=10 * i,
            fmt="pt",
            topology=topology,
            manifest=manifest,
        )
        state = {"meta": meta, "models": {"generator": model.state_dict()}}
        path = root / "run" / "checkpoints" / f"step_{10 * i:08d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        codecs.write(path, state)
    return path


def _swa_ctx(tmp_path, models, *, last_k=3, max_relative=0.5):
    last = _write_run(tmp_path, models)
    cfg = SwaSchema(
        last_k=last_k,
        selection=SelectionSchema(metric="mse"),
        barrier=BarrierSchema(max_relative=max_relative),
    )
    ctx = context([codecs.read(last)], cfg, {"train": batches(seed=2), "val": batches()}, mlp(9))
    return dataclasses.replace(ctx, source_paths=[last], read_state=codecs.read)


def test_swa_averages_the_last_k_step_files_and_releases_the_generator(tmp_path):
    root = pretrained(0)
    models = [fine_tuned(root, s) for s in (1, 2, 3, 4)]
    result = swa.Swa().run(_swa_ctx(tmp_path, models))
    mean = torch.stack([m.state_dict()["0.weight"] for m in models[1:]]).mean(0)
    assert torch.allclose(result.state["models"]["generator"]["0.weight"], mean, atol=1e-6)
    assert result.state["ops"]["swa"]["ingredient_steps"].tolist() == [20, 30, 40]
    assert result.state["meta"]["manifest"]["lifecycle"]["released_part"] == "generator"
    assert set(result.state) == {"meta", "models", "ops"}  # no stale ema or optimiser part
    assert result.report.scored_by == "inference_forward" and len(result.report.ingredients) == 3


def test_swa_refuses_when_the_first_and_last_step_files_are_not_connected(tmp_path):
    with pytest.raises(BarrierRefusedError):
        swa.Swa().run(
            _swa_ctx(tmp_path, [pretrained(0), pretrained(1), pretrained(2)], max_relative=0.01)
        )


def test_a_source_that_is_not_in_a_run_directory_is_refused(tmp_path):
    ctx = _swa_ctx(tmp_path, [pretrained(0)] * 3)
    with pytest.raises(ValueError, match="run directory"):
        swa.Swa().run(dataclasses.replace(ctx, source_paths=[tmp_path / "loose.pt"]))


def _soup_ctx(models, **cfg):
    states = [run_state(m) for m in models]
    config = SoupSchema(selection=SelectionSchema(metric="mse"), **cfg)
    return context(states, config, {"train": batches(seed=2), "val": batches()}, mlp(9))


def test_a_soup_output_releases_the_generator_even_when_the_parent_released_ema():
    root = pretrained(0)
    states = [run_state(fine_tuned(root, s), ema=mlp(5), released_part="ema") for s in (1, 2)]
    ctx = context(
        states,
        SoupSchema(selection=SelectionSchema(metric="mse")),
        {"train": batches(), "val": batches()},
        mlp(9),
    )
    out = soup.SoupUniform().run(ctx).state
    assert out["meta"]["manifest"]["lifecycle"]["released_part"] == "generator" and "ema" not in out


def test_greedy_skips_a_barrier_refused_ingredient_and_keeps_the_rest():
    root = pretrained(0)
    report = (
        soup.SoupGreedy()
        .run(_soup_ctx([fine_tuned(root, 1), mlp(1)], barrier=BarrierSchema(max_relative=0.1)))
        .report
    )
    assert report.accepted == (0,) and [r.source for r in report.refused] == [1]


def test_unread_soup_knobs_are_refused():
    root = pretrained(0)
    with pytest.raises(ValueError, match="last_k"):
        soup.SoupUniform().run(_soup_ctx([fine_tuned(root, 1), fine_tuned(root, 2)], last_k=2))

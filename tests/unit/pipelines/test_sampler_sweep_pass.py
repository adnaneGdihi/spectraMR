"""``run_sampler_sweep`` drives the field-guided validation_step chain once per grid point.

The strategy is the real ``FieldGuidedDiffusionStrategy`` with a stand-in score net; the loop
stand-in calls ``validation_step`` per batch and grades what ``_validation_forward`` returned.
"""

from __future__ import annotations

import json
import math
import types
from pathlib import Path

import pytest
import torch

from spectramr.config.schemas.sampler_sweep import SamplerSweepConfigSchema
from spectramr.core import seeding
from spectramr.core.run_artifacts import SAMPLER_SWEEP_JSON
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.eps_matching import (
    make_alphas_cumprod,
)
from spectramr.infrastructure.training.strategies.field_guided_diffusion_strategy import (
    FieldGuidedDiffusionStrategy,
)
from spectramr.pipelines.sampler_sweep_pass import point_name, run_sampler_sweep
from tests.utils.config_block_stub import block_stub
from tests.utils.weight_table_stub import declare


class _EpsStandIn(torch.nn.Module):
    def __init__(self, acp: torch.Tensor) -> None:
        super().__init__()
        self.acp = acp

    def forward(self, x, *, timesteps, field_strength, cond_image, field_cond, contrast_id=None):
        a = self.acp[timesteps].view(-1, 1, 1, 1)
        tgt = cond_image * (0.6 + 0.4 * field_cond.view(-1, 1, 1, 1))
        return (x - a.sqrt() * tgt) / (1 - a).sqrt().clamp_min(1e-4) + 0.3 * torch.tanh(x)


def _strategy(axis: str, values: list[float]) -> FieldGuidedDiffusionStrategy:
    strat = object.__new__(FieldGuidedDiffusionStrategy)
    strat._fgd_timesteps, strat._fgd_schedule = 100, "cosine"
    strat._fgd_guidance_prob, strat._fgd_guidance_scale, strat._fgd_sampling_steps = 0.1, 3.0, 8
    strat._acp_cache = {}
    strat.device = torch.device("cpu")
    strat.loop_state = LoopState()  # the seam the training loop advances
    acp = make_alphas_cumprod(100, "cosine", device=torch.device("cpu"), dtype=torch.float32)
    strat.env = types.SimpleNamespace(generator=_EpsStandIn(acp))
    # val_loss runs the training objective under the run's autocast.
    strat.amp_helper = types.SimpleNamespace(
        get_autocast_context=lambda: torch.autocast("cpu", enabled=False)
    )
    validation = block_stub("validation", compute_image_metrics=False, val_chunk_size=0)
    validation.sampling.__dict__["sweep"] = SamplerSweepConfigSchema(axis=axis, values=values)
    cfg = types.SimpleNamespace(
        training=None, validation=validation, run=types.SimpleNamespace(seed=7)
    )
    strat.state = types.SimpleNamespace(config=cfg)
    strat.config = cfg
    return declare(strat, eps_matching=1.0)


class _Loop:
    """Calls the production ``validation_step`` per batch; grades the sampled prediction."""

    def __init__(self, strat) -> None:
        self.strat, self.calls = strat, 0
        gen = torch.Generator().manual_seed(1)
        self.batches = [(torch.rand(2, 1, 16, 16, generator=gen),) * 2 for _ in range(2)]
        forward = strat._validation_forward
        self.preds: list[torch.Tensor] = []

        def recording(*args, **kwargs):
            out = forward(*args, **kwargs)
            self.preds.append(out)
            return out

        strat._validation_forward = recording

    def evaluate(self, *, iteration, epoch, csv_file, split, publish_cascade=True):
        assert publish_cascade is False and split == "test"
        self.calls += 1
        self.preds.clear()
        psnrs = []
        b_t = torch.tensor([0.06, 3.0])
        for i, (src, target) in enumerate(self.batches):
            # setup.py forwards the loader batch to an override that reaches batch_data via **kwargs.
            batch = {"input": src, "target": target, "field_strength_target": b_t}
            self.strat.validation_step(
                src, target, field_strength_target=b_t, batch_idx=i, batch_data=batch
            )
            mse = float((self.preds[-1] - target).pow(2).mean())
            psnrs.append(10 * math.log10(1.0 / mse))
        return {"val_psnr": sum(psnrs) / len(psnrs), "val_ssim": 0.5}


@pytest.mark.parametrize(("axis", "values"), [("cfg", [1.0, 2.0, 4.0]), ("nfe", [2, 8])])
def test_each_point_resamples_on_the_one_strategy(tmp_path: Path, monkeypatch, axis, values) -> None:
    strat = _strategy(axis, values)
    loop = _Loop(strat)
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=7))  # the stamp is the plan's
    payload = run_sampler_sweep(
        loop, strat, strat.config, tmp_path, tmp_path / "test",
        iteration=10, weights="best", weights_iteration=9, write=True,
    )  # fmt: skip
    assert loop.calls == len(values)
    psnrs = [p["metrics"]["psnr"] for p in payload["points"]]
    assert len(set(psnrs)) == len(values)  # every point sampled differently
    assert all(p["sampler_reads"] == 2 for p in payload["points"])  # one read per batch
    assert getattr(strat, "_sampler_sweep_point", None) is None
    written = json.loads((tmp_path / SAMPLER_SWEEP_JSON).read_text())
    assert written == payload
    prov = written["provenance"]
    assert (prov["axis"], prov["seed"], prov["weights"], prov["weights_iteration"]) == (
        axis, 7, "best", 9,
    )  # fmt: skip
    assert (tmp_path / "test" / "sweep" / point_name(axis, values[-1])).is_dir()
    assert not (tmp_path / "final_eval.json").exists()  # the headline pass is not touched
    # same seed per point: re-running one value reproduces it exactly
    again = run_sampler_sweep(
        _Loop(strat), strat, strat.config, tmp_path, tmp_path / "test",
        iteration=10, weights="best", weights_iteration=9, write=False,
    )  # fmt: skip
    assert [p["metrics"]["psnr"] for p in again["points"]] == psnrs


def test_a_point_no_sampler_read_is_recorded_not_raised(tmp_path: Path, caplog) -> None:
    strat = _strategy("nfe", [2, 4])

    class _Deaf:
        def evaluate(self, **_):
            return {"val_psnr": 30.0}

    payload = run_sampler_sweep(
        _Deaf(), strat, strat.config, tmp_path, tmp_path / "test",
        iteration=0, weights="final", weights_iteration=None, write=True,
    )  # fmt: skip
    assert payload["status"] == "failed" and payload["points"] == []
    assert (
        payload["failure"]["value"] == 2.0
        and "no validation sampler" in payload["failure"]["error"]
    )
    assert json.loads((tmp_path / SAMPLER_SWEEP_JSON).read_text()) == payload
    assert any("[SamplerSweep]" in r.message and r.levelname == "ERROR" for r in caplog.records)


def test_a_failing_later_point_keeps_the_completed_ones(tmp_path: Path) -> None:
    strat = _strategy("nfe", [2, 4, 8])
    loop = _Loop(strat)
    real = loop.evaluate

    def flaky(**kw):
        if loop.calls == 1:
            raise MemoryError("boom")
        return real(**kw)

    loop.evaluate = flaky
    payload = run_sampler_sweep(
        loop, strat, strat.config, tmp_path, tmp_path / "test",
        iteration=0, weights="final", weights_iteration=None, write=True,
    )  # fmt: skip
    assert [p["value"] for p in payload["points"]] == [2.0]
    assert payload["status"] == "failed" and payload["failure"]["value"] == 4.0
    assert getattr(strat, "_sampler_sweep_point", None) is None


def test_no_sweep_declared_is_a_no_op(tmp_path: Path) -> None:
    cfg = types.SimpleNamespace(validation=block_stub("validation"))
    assert run_sampler_sweep(
        None, None, cfg, tmp_path, tmp_path, iteration=0, weights="final",
        weights_iteration=None, write=True,
    ) is None  # fmt: skip


def test_point_names() -> None:
    assert point_name("nfe", 16.0) == "nfe_16"
    assert point_name("cfg", 2.5) == "cfg_2.5"

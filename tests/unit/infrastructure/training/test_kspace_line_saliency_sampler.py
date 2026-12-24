"""The line saliency through a real cold-diffusion reverse loop, on the test-pass path.

No network is built. The arm's real forward process comes from its YAML
(``build_process_from_config``); the sampler is ``get_sampler("cold_mri")`` built exactly as
``scripts/diagnostics/reverse_hallucination_stress.py`` builds it, around an identity
stand-in denoiser. The host runs the real ``_generate_validation_prediction`` (with the
perturbation seam), ``_cold_rung_input_and_mask``, ``_sample_multistep_chunked`` and the
scoring views; ``run_test_pass`` binds the recorder and the loop calls the hook that
``DiffusionTrainingStrategy.validation_step`` calls after its cascade.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.kspace_line_saliency_sampler import (
    SamplerLineSaliencyRecorder,
)
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from tests.unit.infrastructure.training import _saliency_sampler_harness as sh
from tests.unit.infrastructure.training.strategies._diffusion_source import (
    prediction_source,
    validation_source,
)

N = sh.N


@pytest.fixture(scope="module")
def arm() -> SimpleNamespace:
    return sh.build_arm()


def test_the_validation_step_calls_the_sampler_hook_after_the_cascade() -> None:
    source = validation_source()
    cascade = source.index("self._last_cascade_rows.extend(cascade_rows)")
    assert source.index("observe_sampler(") > cascade
    seam = prediction_source()
    assert seam.index('vars(self).get("_line_saliency_perturb")') > seam.index(
        "self._cold_rung_input_and_mask("
    )


def test_a_cold_sampler_arm_writes_the_saliency_through_the_test_pass(arm, tmp_path) -> None:
    from spectramr.pipelines.test_pass import run_test_pass
    from spectramr.pipelines.test_pass_saliency import LINE_SALIENCY_CSV

    knob = KSpaceLineSaliencyConfigSchema(enabled=True, line_stride=32, chunk=4, cascade_rung=8.0)
    host = sh.host(arm, knob)
    pipeline = SimpleNamespace(data_loaders={"test": object()})
    run_test_pass(
        sh.Loop(host, sh.batch()), pipeline, host, host.config, tmp_path, iteration=1, weights="w"
    )
    with (tmp_path / "test" / LINE_SALIENCY_CSV).open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["line"]) for r in rows] == list(range(0, N, 32))
    modes = {int(r["line"]): (r["mode"], r["skip_reason"]) for r in rows}
    assert modes[0] == ("skipped", "not_in_reference_support")  # never acquired
    assert {m for m, _ in modes.values()} >= {"drop", "add"}
    written = json.loads((tmp_path / "test_metrics.json").read_text())["kspace_line_saliency"]
    assert written["refused"] is None
    assert written["applied"]["forward_kind"] == "sampler"
    assert (written["applied"]["max_slices"], written["applied"]["line_stride"]) == (2, 32)
    # Every probe ran the reverse loop on a batch of copies, through the one sampler.
    assert max(host.generator_model.calls) > 1
    probed = [r for r in rows if r["mode"] != "skipped"]
    assert all(r["perturbed_error"] for r in probed)
    # A dropped line can only lose information the identity denoiser kept.
    drops = [float(r["saliency"]) for r in probed if r["mode"] == "drop"]
    assert max(drops) > 0
    assert vars(host)["_line_saliency_perturb"] is None


def test_the_probe_restores_the_scoring_stash(arm) -> None:
    knob = KSpaceLineSaliencyConfigSchema(enabled=True, line_stride=64, chunk=8, cascade_rung=8.0)
    host = sh.host(arm, knob)
    sentinel = object()
    vars(host)["_rung_mask"] = sentinel
    recorder = SamplerLineSaliencyRecorder(
        cascade_rung=8.0, pe_dim=-1, max_slices=1, line_stride=64, chunk=8
    )
    b = sh.batch()
    recorder.observe_sampler(host, b["input"], b["target"], b, torch.ones(1))
    assert recorder.refusal is None and len(recorder.slices) == 1
    assert vars(host)["_rung_mask"] is sentinel
    assert recorder.slices[0]["timestep"] == 20


def test_an_identity_rung_is_refused(arm) -> None:
    knob = KSpaceLineSaliencyConfigSchema(enabled=True)
    host = sh.host(arm, knob)
    recorder = SamplerLineSaliencyRecorder(
        cascade_rung=1.0, pe_dim=-1, max_slices=1, line_stride=64, chunk=8
    )
    b = sh.batch()
    recorder.observe_sampler(host, b["input"], b["target"], b, torch.ones(1))
    assert recorder.refusal is not None and "identity mask" in recorder.refusal


@pytest.mark.parametrize("normalized", [False, True])
def test_the_saliency_scores_in_the_frame_the_cascade_scores_in(normalized: bool) -> None:
    """Per-copy nrmse from cold_scoring_views equals _compute_validation_metrics' val_nrmse."""
    import sys

    import spectramr.core.metrics.evaluation_metrics  # noqa: F401
    from spectramr.core.metrics.computer import ValidationMetricsComputer
    from spectramr.core.metrics.registry import get_metric
    from spectramr.core.metrics.types import ValidationMetricsConfig
    from spectramr.infrastructure.training.kspace_line_saliency_cold_scoring import (
        cold_scoring_views,
    )

    sys.path.insert(0, str(Path(__file__).parent / "strategies"))
    from test_diffusion_validation_sync_budget import _strategy

    host = _strategy()
    host._is_cold_diffusion = MagicMock(return_value=True)
    host.config.validation.scoring.output_transform = "ifft_magnitude"
    host.config.data.processing = DataProcessingConfigSchema(
        enable_kspace_normalization=normalized, enable_log_scaling=False
    )
    host.config.data.coils = None
    host.config.model.output_type = "kspace"
    host.validation_metrics_computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": ["nrmse"]}), device="cpu"
    )
    stashes = (
        "_rung_mask",
        "_rung_acquired",
        "_rung_measured_maps",
        "_rung_gain_proposals",
        "_ensemble_members",
        "_residual_rung",
        "_calibration_rung",
    )
    for name in stashes:
        setattr(host, name, None)
    host._select_batch_compatible_smaps = MethodType(
        MetricsMixin._select_batch_compatible_smaps, host
    )
    g = torch.Generator().manual_seed(0)
    k = fft2c(torch.randn(1, 1, 32, 32, generator=g, dtype=torch.complex64))
    target = torch.cat([k.real, k.imag], 1)
    pred = target + 0.1 * torch.randn(target.shape, generator=g)
    scale = torch.full((1,), 2.5)
    scored = DiffusionTrainingStrategy._compute_validation_metrics(
        host,
        pred,
        target,
        target.clone(),
        torch.zeros(1, dtype=torch.long),
        None,
        scale,
        batch_idx=3,
        emit_reports=False,
    )
    views = cold_scoring_views(host, pred, target, None, scale)
    mine = torch.vmap(get_metric("nrmse").compute_metric)(views.pred, views.target)
    assert float(mine[0]) == pytest.approx(scored["val_nrmse"], rel=1e-6)

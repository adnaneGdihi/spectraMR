"""The Stage A residual on the production validation path of ``DiffusionTrainingStrategy``.

Generation runs the real ``_generate_validation_prediction`` on a cold-branch host whose sampler
returns a fixed mean; scoring runs the real ``_compute_validation_metrics`` on that rung.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.heldout_sampler_judge import COMPOSITE_NAME, SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.pooled_ratio import pool_ratio_columns
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.diffusion import strategy as diffusion_module
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

from . import _residual_fixtures as fx
from ._diffusion_source import patch_noise_sigma_source

RINGS = ("mid1", "mid2", "high")
SPREAD = [f"ring_spread_ratio_{r}" for r in RINGS]
ENERGY = [f"ring_heldout_energy_score_{r}" for r in RINGS]
_BOUND = (
    "_draw_residual_members",
    "_residual_references",
    "_measurement_aware_metrics",
    "_resolve_validation_ensemble",
    "_resolve_residual_ensemble",
    "_residual_key",
    "_calibration_support",
    "finish_residual_calibration",
    "_scoring_noise_factor",
)


def _computer(names) -> ValidationMetricsComputer:
    return ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in names])
    )


def _host(
    tmp: Path,
    data: dict,
    *,
    mode: str = "calibrated_gaussian",
    names=("psnr",),
    whitened: bool = False,
    **residual,
) -> MagicMock:
    """A cold-branch host: real generation, sampler stubbed to return the batch's mean."""
    mock = MagicMock()
    mock._is_cold_diffusion.return_value = True
    mock._is_latent_diffusion.return_value = False
    mock._contrast_idx_from_batch = DiffusionTrainingStrategy._contrast_idx_from_batch
    mock._cold_rung_input_and_mask = MethodType(
        DiffusionTrainingStrategy._cold_rung_input_and_mask, mock
    )
    for name in _BOUND:
        setattr(mock, name, MethodType(getattr(DiffusionTrainingStrategy, name), mock))
    process = SimpleNamespace(line_dim=-1, num_timesteps=8, mask_type="equispaced")
    mock.generator_model = SimpleNamespace(
        sample=lambda *a, **k: None,
        sampler_seed=fx.SEED,
        sampler_sigma=0.0,
        kspace_process=process,
        last_reverse_stats=None,
    )
    cfg = fx.config(mode=mode, **residual)
    cfg.data.coils.whitening.enabled = whitened
    mock.config = SimpleNamespace(
        model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        validation=SimpleNamespace(
            loader=SimpleNamespace(chunk_size=64), sampling=cfg.validation.sampling
        ),
        data=cfg.data,
        training=None,
    )
    checkpoint, _ = fx.artifact(tmp, cfg)
    mock._calibration_pass = mock._calibration_rung = None
    mock.residual_checkpoint, mock._residual_seam, mock.ensemble_provenance = (
        str(checkpoint),
        None,
        None,
    )
    mock._residual_accelerations.return_value = [fx.ACCEL]
    mock.validation_metrics_computer = _computer(names)
    mock._measurement_noise_sigma.return_value = data["sigma"]
    mock._acquired_plane_of.return_value = None
    mock._smaps_from_measured_input.return_value = data["maps"]
    mock.generate_and_process_mask.side_effect = lambda **k: data["mask"]
    mock._apply_masking_and_verify.side_effect = lambda x, m, **_: x * m
    mock._resolve_validation_sampling_steps.return_value = 4
    mock.sampler_calls = []

    def _sample(gen_, measurement, mask_, steps, **kwargs):
        mock.sampler_calls.append(kwargs)
        return fx.interleaved(data["mu"])

    mock._sample_multistep_chunked.side_effect = _sample
    return mock


def _generate(
    mock: MagicMock, data: dict, batch_data: dict | None = None, *, batch_idx: int | None = 0
) -> torch.Tensor:
    inp = fx.interleaved(data["full"])
    return DiffusionTrainingStrategy._generate_validation_prediction(
        mock,
        input_batch=inp,
        target_batch=inp.clone(),
        timestep=torch.ones(fx.BATCH, dtype=torch.long),
        batch_data=batch_data or {"contrast": list(fx.CONTRASTS)},
        kwargs={} if batch_idx is None else {"batch_idx": batch_idx},
        with_second_repetition=False,
        accel=fx.ACCEL,
    )


@pytest.fixture(autouse=True)
def _whitened_source(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_noise_sigma_source(monkeypatch, lambda config: "whitened")


def test_mu_is_bit_identical_and_the_sampler_runs_once_at_n4(tmp_path: Path) -> None:
    """PLANTED: a per-member sampler call (N network passes) or a member mean as the prediction."""
    data = fx.batch()
    off_host, on_host = _host(tmp_path / "off", data, mode="none"), _host(tmp_path / "on", data)
    off, on = _generate(off_host, data), _generate(on_host, data)
    assert torch.equal(off, on)
    assert len(off_host.sampler_calls) == len(on_host.sampler_calls) == 1
    assert on_host._forward_through_model.call_count == 0
    assert on_host._residual_rung.members.shape[0] == 4
    assert not isinstance(off_host._residual_rung, diffusion_module.ResidualRung)
    assert on_host.ensemble_provenance["residual"]["artifact_sha256"]


def test_two_validation_batches_draw_different_residuals(tmp_path: Path) -> None:
    """PLANTED: the seed rebuilt per batch gave row b of member i one eps in every batch."""
    data = fx.batch()
    host = _host(tmp_path, data)
    _generate(host, data, batch_idx=0)
    first = host._residual_rung.members
    _generate(host, data, batch_idx=1)
    second = host._residual_rung.members
    _generate(host, data, batch_idx=1)
    assert not torch.equal(first, second)
    assert torch.equal(host._residual_rung.members, second)
    with pytest.raises(RuntimeError, match="batch_idx"):
        _generate(host, data, batch_idx=None)


def test_members_do_not_depend_on_which_judge_metrics_are_declared(tmp_path: Path) -> None:
    data = fx.batch()
    plain = _host(tmp_path / "a", data, names=("psnr", *SPREAD))
    energy = _host(tmp_path / "b", data, names=("psnr", *SPREAD, *ENERGY))
    _generate(plain, data), _generate(energy, data)
    assert torch.equal(plain._residual_rung.members, energy._residual_rung.members)


def _scoring_host(gen_host: MagicMock, data: dict, names, whitened: bool = False) -> MagicMock:
    """A host for the real ``_compute_validation_metrics``, handed the generation host's rung."""
    mock = MagicMock()
    mock.config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(
                enable_image_metrics=True,
                domain="image",
                output_transform="none",
                measurement_maps="off",
            )
        ),
        model=SimpleNamespace(model_type="kspace_cold_diffusion", input_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=True, enable_log_scaling=False
            ),
            coils=SimpleNamespace(whitening=SimpleNamespace(enabled=whitened)),
        ),
        metrics=MetricsConfigSchema(),
    )
    mock._is_cold_diffusion = MagicMock(return_value=True)
    mock._process_degrades_off_grid = lambda: False  # a Cartesian arm: the mask is the measured support
    mock._metric_transform_views = MethodType(MetricsMixin._metric_transform_views, mock)
    mock._apply_metric_transforms = MethodType(MetricsMixin._apply_metric_transforms, mock)
    for name in _BOUND:
        setattr(mock, name, MethodType(getattr(DiffusionTrainingStrategy, name), mock))
    for attr in (
        "_MEASUREMENT_AWARE_METRICS",
        "_K_SPACE_METRICS",
        "_PRED_SCALE_WARN_FRACTION",
        "_ZF_BASELINE_METRICS",
    ):
        setattr(mock, attr, getattr(DiffusionTrainingStrategy, attr))
    mock._select_batch_compatible_smaps = lambda b: data["maps"]
    mock._measure_prediction_scale = lambda p, t: {
        "pred_above_target_fraction": 0.0,
        "target_abs_max": 1.0,
        "pred_target_scale_ratio": 1.0,
    }
    mock._convert_metrics_to_floats = lambda d: d
    mock.validation_metrics_computer = _computer(names)
    mock._zf_measurement = fx.interleaved(data["full"] * data["mask"])
    mock._rung_mask, mock._rung_acquired = data["mask"], None
    mock._ensemble_members = mock._rung_measured_maps = mock._rung_gain_proposals = None
    mock._residual_rung = gen_host._residual_rung
    mock._calibration_rung = gen_host._calibration_rung
    mock._calibration_pass = gen_host._calibration_pass
    return mock


#: The loader's kspace_scale: every tensor, the members and the noise factor scale by it.
SCALE = 3.0


def _score(gen_host: MagicMock, data: dict, names, unwhitener: torch.Tensor | None = None) -> dict:
    target = fx.interleaved(data["obj"])
    refs = {k: fx.interleaved(data[k]) for k in ("heldout_a", "heldout_b")}
    refs["heldout_b_present"] = torch.ones(fx.BATCH, dtype=torch.bool)
    if unwhitener is not None:
        refs["coil_unwhitener"] = unwhitener
    return DiffusionTrainingStrategy._compute_validation_metrics(
        _scoring_host(gen_host, data, names, whitened=unwhitener is not None),
        fx.interleaved(data["mu"]),
        target,
        fx.interleaved(data["full"]),
        torch.zeros(fx.BATCH, dtype=torch.long),
        refs,
        torch.full((fx.BATCH,), SCALE),
    )


def test_the_sampler_judge_scores_the_members_on_the_production_path(tmp_path: Path) -> None:
    """Finite on the model pass; absent from the zero-filled pass; the selector pools by rule."""
    names = ("psnr", "ring_heldout_slope_high_unmeasured", *SAMPLER_JUDGE_METRICS)
    data = fx.batch()
    gen = _host(tmp_path, data, names=names)
    _generate(gen, data)
    out = _score(gen, data, names)
    for name in (*SPREAD, *ENERGY, COMPOSITE_NAME):
        assert math.isfinite(out[f"val_{name}"]), name
    # Members on mu's seams (decompress, basis, scale): a member left unscaled reads 1/9 or 9.
    assert all(0.5 < out[f"val_{n}"] < 2.0 for n in SPREAD), [out[f"val_{n}"] for n in SPREAD]
    assert not any(k.startswith("val_zf_") and k[7:] in SAMPLER_JUDGE_METRICS for k in out)
    assert any(k.startswith("val_zf_ring_heldout_slope") for k in out)
    # The pass value is the pooled rule over the sum columns, two batches pooled as one pass.
    second = fx.batch(seed=1)
    gen2 = _host(tmp_path / "2", second, names=names)
    _generate(gen2, second)
    rows = [out, _score(gen2, second, names)]
    pooled = pool_ratio_columns({k: sum(r[k] for r in rows) / 2 for k in rows[0]})
    spreads = [pooled[f"val_{n}"] for n in SPREAD]
    assert pooled[f"val_{COMPOSITE_NAME}"] == pytest.approx(
        sum(abs(math.log(s)) for s in spreads) / 3, rel=1e-9
    )


def test_a_noise_factor_off_the_repetitions_frame_is_refused(tmp_path: Path) -> None:
    """PLANTED: the factor must carry the repetitions' scale (A1's check, once per pass)."""
    data = fx.batch()
    gen = _host(tmp_path, data, names=("psnr", *ENERGY))
    _generate(gen, data)
    data["sigma"] = data["sigma"] * 1.5
    gen._residual_rung = diffusion_module.ResidualRung(
        **{**gen._residual_rung.__dict__, "noise_factor": gen._residual_rung.noise_factor * 1.5}
    )
    with pytest.raises(ValueError, match="member_noise_factor does not match"):
        _score(gen, data, ("psnr", *ENERGY))


def test_a_residual_outside_validate_only_is_refused() -> None:
    host = MagicMock()
    host.config = SimpleNamespace(validation=SimpleNamespace(sampling=fx.sampling()))
    with pytest.raises(ConfigurationError, match="validate-only"):
        DiffusionTrainingStrategy.bind_residual_checkpoint(host, "ckpt.pt", validate_only=False)
    DiffusionTrainingStrategy.bind_residual_checkpoint(host, "ckpt.pt", validate_only=True)
    assert host.residual_checkpoint == "ckpt.pt"


def test_the_snapshot_declares_the_sample_the_std_and_extra_residual(tmp_path: Path) -> None:
    data = fx.batch()
    gen = _host(tmp_path, data)
    hr = _generate(gen, data)
    gen.env, gen._zf_measurement, gen._rung_mask = None, None, None
    DiffusionTrainingStrategy._emit_cascade_val_snapshot(
        gen, hr, hr, accel=8, timestep=3, residual_sample=gen._residual_rung.members[0]
    )
    tensors = gen.save_debug_snapshot.call_args.args[0]
    kwargs = gen.save_debug_snapshot.call_args.kwargs
    assert torch.equal(tensors["sample_post_residual"], gen._residual_rung.members[0])
    assert torch.equal(tensors["residual_kspace_std"], gen._residual_rung.std)
    assert "sample_post_residual" in kwargs["in_kspace_keys"]
    assert "residual_kspace_std" not in kwargs["in_kspace_keys"]
    residual = kwargs["extra"]["residual"]
    assert (
        residual["mode"] == "calibrated_gaussian"
        and residual["seed"] == fx.SEED
        and residual["n"] == 4
    )
    assert residual["artifact_sha256"] == gen._residual_seam.artifact_sha256
    assert len(residual["gate_open"]) == fx.BATCH

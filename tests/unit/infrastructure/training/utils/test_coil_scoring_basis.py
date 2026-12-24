"""Validation scores a coil-whitened arm in raw coils, where predict returns them.

The consumer tests drive the real ``DiffusionTrainingStrategy._compute_validation_metrics``
on synthetic 4-coil k-space with a fixed prediction (no model is built): the same arm
scored from whitened tensors plus ``coil_unwhitener`` must read exactly what it reads
from the raw tensors, judge slopes and ring powers included.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import (
    CoilsConfigSchema,
    CoilWhiteningConfigSchema,
    DataProcessingConfigSchema,
)
from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils, zca_whitener
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    UNWHITENER_KEY,
    batch_unwhitener,
    raw_basis_batch,
    stashed_unwhitener,
    to_raw_basis,
)
from tests.unit.infrastructure.training.strategies._diffusion_source import patch_everywhere

_B, _C, _N = 2, 4, 16
_JUDGE = (
    "ring_heldout_slope_mid1_unmeasured",
    "ring_heldout_slope_mid2_unmeasured",
    "ring_power_ratio_mid1",
    "ring_power_ratio_high",
    "acquired_bin_nrmse",
    "unacquired_bin_nrmse",
)
_NAMES = ("psnr", *_JUDGE, *INPUT_NOISE_GAIN_METRICS)


def _complex(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _interleaved(k: torch.Tensor) -> torch.Tensor:
    b, c, h, w = k.shape
    return torch.view_as_real(k).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w)


def _sigma() -> torch.Tensor:
    a = _complex(_C, _C, seed=11)
    return (a @ a.conj().T / _C + 0.3 * torch.eye(_C)).to(torch.complex64)


def _raw_case() -> dict[str, torch.Tensor]:
    """Raw-coil target, held-out repetition, an identity-network prediction, maps, mask."""
    mask = torch.zeros(_B, 1, _N, _N)
    mask[..., ::4, :] = 1.0
    mask[..., _N // 2 - 1 : _N // 2 + 1, :] = 1.0
    target = _complex(_B, _C, _N, _N, seed=1)
    heldout = target + 0.3 * _complex(_B, _C, _N, _N, seed=2)
    heldout_b = target + 0.3 * _complex(_B, _C, _N, _N, seed=5)
    measured = (target + 0.3 * _complex(_B, _C, _N, _N, seed=3)) * mask
    other = _complex(_B, _C, _N, _N, seed=6)
    pred = measured + (1 - mask) * (0.5 * heldout + 0.4 * other)
    return {
        "target": target,
        "heldout_a": heldout,
        "heldout_b": heldout_b,
        "measured": measured,
        "pred": pred,
        "gain_first": 0.25 * measured + 0.1 * other * mask,
        "gain_second": 0.25 * heldout * mask,
        # Unit coil-RSS, as the estimator returns them.
        "maps": unit_coil_rss(_complex(_B, _C, _N, _N, seed=4)),
        "mask": mask,
    }


def _host(case: dict[str, torch.Tensor], *, whitened: bool) -> MagicMock:
    mock = MagicMock()
    coils = CoilsConfigSchema(whitening=CoilWhiteningConfigSchema(enabled=whitened))
    mock.config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(
                enable_image_metrics=True,
                domain="image",
                output_transform="ifft_sense_adjoint",
                measurement_maps="off",
            )
        ),
        model=SimpleNamespace(model_type="kspace_cold_diffusion", input_type="kspace"),
        data=SimpleNamespace(
            processing=DataProcessingConfigSchema(
                enable_kspace_normalization=True, enable_log_scaling=False
            ),
            coils=coils,
        ),
        metrics=MetricsConfigSchema(),
    )
    mock._is_cold_diffusion = MagicMock(return_value=True)
    mock._process_degrades_off_grid = lambda: False  # a Cartesian arm: the mask is the measured support
    mock._metric_transform_views = MethodType(MetricsMixin._metric_transform_views, mock)
    mock._apply_metric_transforms = MethodType(MetricsMixin._apply_metric_transforms, mock)
    mock._measurement_aware_metrics = MethodType(
        DiffusionTrainingStrategy._measurement_aware_metrics, mock
    )
    mock._MEASUREMENT_AWARE_METRICS = DiffusionTrainingStrategy._MEASUREMENT_AWARE_METRICS
    mock._K_SPACE_METRICS = DiffusionTrainingStrategy._K_SPACE_METRICS
    mock._select_batch_compatible_smaps = lambda batch: case["maps"][:batch]
    mock._measure_prediction_scale = lambda pred, target: {
        "pred_above_target_fraction": 0.0,
        "target_abs_max": 1.0,
        "pred_target_scale_ratio": 1.0,
    }
    mock._convert_metrics_to_floats = lambda d: d
    mock._PRED_SCALE_WARN_FRACTION = DiffusionTrainingStrategy._PRED_SCALE_WARN_FRACTION
    mock._ZF_BASELINE_METRICS = DiffusionTrainingStrategy._ZF_BASELINE_METRICS
    mock.validation_metrics_computer = ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in _NAMES])
    )
    mock._zf_measurement = _interleaved(case["measured"])
    mock._rung_mask = case["mask"]
    mock._rung_acquired = None
    mock._ensemble_members = None
    mock._rung_measured_maps = None
    mock._rung_gain_proposals = (
        _interleaved(case["gain_first"]),
        _interleaved(case["gain_second"]),
    )
    mock._scoring_unwhitener = None
    return mock


def _score(case: dict[str, torch.Tensor], unwhitener: torch.Tensor | None) -> dict[str, float]:
    host = _host(case, whitened=unwhitener is not None)
    batch = {
        "heldout_a": _interleaved(case["heldout_a"]),
        "heldout_b": _interleaved(case["heldout_b"]),
        "heldout_b_present": torch.ones(_B),
    }
    if unwhitener is not None:
        batch[UNWHITENER_KEY] = unwhitener
    out = DiffusionTrainingStrategy._compute_validation_metrics(
        host,
        _interleaved(case["pred"]),
        _interleaved(case["target"]),
        _interleaved(case["measured"]),
        torch.zeros(_B, dtype=torch.long),
        batch,
        torch.ones(_B),
    )
    return {k: float(v) for k, v in out.items() if k.startswith("val_") and k[4:] in _NAMES}


def _whitened_case() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    whiten, unwhiten = zca_whitener(_sigma())
    raw = _raw_case()
    case = {k: v if k == "mask" else whiten_coils(v, whiten) for k, v in raw.items()}
    # Maps estimated on whitened k-space are unit-RSS in the whitened basis: unit(W S).
    case["maps"] = unit_coil_rss(case["maps"])
    return case, unwhiten.expand(_B, _C, _C).clone()


def test_a_whitened_arm_scores_what_its_raw_coils_score() -> None:
    """Val metrics, judge slopes and the input-noise gain equal the raw-basis values."""
    evals = torch.linalg.eigvalsh(_sigma().to(torch.complex128))
    assert float(evals[-1] / evals[0]) > 4.0, "a near-isotropic Sigma would hide a map scale error"
    raw = _score(_raw_case(), None)
    case, unwhitener = _whitened_case()
    whitened = _score(case, unwhitener)
    assert set(raw) == {f"val_{n}" for n in _NAMES}
    for name, value in raw.items():
        assert whitened[name] == pytest.approx(value, rel=1e-4, abs=1e-5), name


def test_the_whitened_basis_itself_reads_differently() -> None:
    """The check above is not vacuous: W is non-unitary, so slopes and ring powers move."""
    case, _ = _whitened_case()
    raw = _score(_raw_case(), None)
    in_whitened_basis = _score(case, None)
    moved = [
        n
        for n in _JUDGE
        if in_whitened_basis[f"val_{n}"] != pytest.approx(raw[f"val_{n}"], rel=1e-3)
    ]
    assert moved, "whitening changed no judge value; the raw-basis test would pass vacuously"


def test_skipping_the_seam_is_caught(monkeypatch) -> None:
    """PLANTED: a seam that forgets to unwhiten scores in the whitened basis."""
    patch_everywhere(monkeypatch, "to_raw_basis_all", lambda tensors, _u: dict(tensors))
    patch_everywhere(monkeypatch, "to_raw_basis", lambda x, _u: x)
    raw = _score(_raw_case(), None)
    case, unwhitener = _whitened_case()
    whitened = _score(case, unwhitener)
    assert any(whitened[f"val_{n}"] != pytest.approx(raw[f"val_{n}"], rel=1e-3) for n in _JUDGE)


def test_a_whitening_arm_without_its_unwhitener_raises() -> None:
    case, _ = _whitened_case()
    host = _host(case, whitened=True)
    with pytest.raises(ValueError, match="scored in the whitened basis"):
        DiffusionTrainingStrategy._compute_validation_metrics(
            host,
            _interleaved(case["pred"]),
            _interleaved(case["target"]),
            _interleaved(case["measured"]),
            torch.zeros(_B, dtype=torch.long),
            {
                "heldout_a": _interleaved(case["heldout_a"]),
                "heldout_b": _interleaved(case["heldout_b"]),
                "heldout_b_present": torch.ones(_B),
            },
            torch.ones(_B),
        )


# -- the helpers ---------------------------------------------------------------------------


def test_an_undeclared_unwhitener_raises() -> None:
    config = SimpleNamespace(data=SimpleNamespace(coils=CoilsConfigSchema()))
    with pytest.raises(ValueError, match="does not declare"):
        batch_unwhitener({UNWHITENER_KEY: torch.eye(_C).unsqueeze(0)}, config)
    assert batch_unwhitener({}, config) is None


def test_a_missing_training_stash_raises_only_on_a_whitening_arm() -> None:
    off = SimpleNamespace(data=SimpleNamespace(coils=CoilsConfigSchema()))
    on = SimpleNamespace(
        data=SimpleNamespace(coils=CoilsConfigSchema(whitening=CoilWhiteningConfigSchema(enabled=True)))
    )
    assert stashed_unwhitener(None, off) is None
    eye = torch.eye(_C, dtype=torch.complex64).unsqueeze(0)
    assert stashed_unwhitener(eye, on) is eye
    with pytest.raises(ValueError, match="stashed no"):
        stashed_unwhitener(None, on)


def test_depth_folded_rows_take_their_samples_matrix() -> None:
    u = torch.stack([torch.eye(_C), 2 * torch.eye(_C)]).to(torch.complex64)
    x = torch.ones(4, 2 * _C, 3, 5)
    out = to_raw_basis(x, u)
    assert torch.equal(out[:2], x[:2]) and torch.equal(out[2:], 2 * x[2:])
    with pytest.raises(ValueError, match="cannot pair"):
        to_raw_basis(torch.ones(3, 2 * _C, 3, 5), u)
    assert to_raw_basis(x, None) is x


def test_the_snapshot_batch_shows_raw_coils_and_raw_maps() -> None:
    whiten, unwhiten = zca_whitener(_sigma())
    raw = _raw_case()
    tensors = {
        "input": _interleaved(whiten_coils(raw["measured"], whiten)),
        "target": _interleaved(whiten_coils(raw["target"], whiten)),
        "sensitivity_complex": unit_coil_rss(whiten_coils(raw["maps"], whiten)),
        "sensitivity": unit_coil_rss(whiten_coils(raw["maps"], whiten)).abs(),
        "mask": raw["mask"],
        UNWHITENER_KEY: unwhiten.expand(_B, _C, _C).clone(),
    }
    out, notes = raw_basis_batch(tensors)
    assert notes["sensitivity_complex"] == "raw"
    torch.testing.assert_close(out["input"], _interleaved(raw["measured"]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out["target"], _interleaved(raw["target"]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out["sensitivity_complex"], raw["maps"], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out["sensitivity"], raw["maps"].abs(), rtol=1e-4, atol=1e-4)
    assert out["mask"] is tensors["mask"]
    plain, plain_notes = raw_basis_batch({"input": tensors["input"]})
    assert plain["input"] is tensors["input"] and plain_notes == {}


def _torchio_5d(k: torch.Tensor, depth: int) -> torch.Tensor:
    """Complex ``[B*D, C, H, W]`` (sample-major) -> TorchIO's ``[B, 2C, H, W, D]``."""
    x = _interleaved(k)
    b = x.shape[0] // depth
    return x.reshape(b, depth, *x.shape[1:]).permute(0, 2, 3, 4, 1).contiguous()


@pytest.mark.parametrize("depth", [1, 3])
def test_a_torchio_5d_batch_is_folded_for_the_mix(depth) -> None:
    """The train/val snapshot batch arrives ``[B, 2C, H, W, D]``; the mix runs per slice."""
    whiten, unwhiten = zca_whitener(_sigma())
    raw_k = _complex(_B * depth, _C, 6, 6, seed=21)
    raw_maps = unit_coil_rss(_complex(_B * depth, _C, 6, 6, seed=22))
    white_k = whiten_coils(raw_k, whiten)
    white_maps = unit_coil_rss(whiten_coils(raw_maps, whiten))
    maps_5d = white_maps.reshape(_B, depth, _C, 6, 6).permute(0, 2, 3, 4, 1).contiguous()
    tensors = {
        "input": _torchio_5d(white_k, depth),
        "target": _torchio_5d(white_k, depth),
        "coil_maps": maps_5d,
        UNWHITENER_KEY: unwhiten.expand(_B, _C, _C).clone(),
    }
    out, notes = raw_basis_batch(tensors)
    assert out["input"].shape == (_B, 2 * _C, 6, 6, depth)
    torch.testing.assert_close(out["input"], _torchio_5d(raw_k, depth), rtol=1e-4, atol=1e-4)
    expected_maps = raw_maps.reshape(_B, depth, _C, 6, 6).permute(0, 2, 3, 4, 1)
    torch.testing.assert_close(out["coil_maps"], expected_maps, rtol=1e-4, atol=1e-4)
    assert notes["coil_maps"] == "raw"


def test_magnitude_only_maps_are_noted_not_raised() -> None:
    """The snapshot must not stop training: a magnitude map stays and is named."""
    _, unwhiten = zca_whitener(_sigma())
    magnitude = torch.rand(_B, _C, 6, 6, 1)
    out, notes = raw_basis_batch(
        {"coil_maps": magnitude, UNWHITENER_KEY: unwhiten.expand(_B, _C, _C).clone()}
    )
    assert out["coil_maps"] is magnitude
    assert notes["coil_maps"].startswith("whitened")

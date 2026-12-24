"""Contract I5: train_* scores a coil-whitened arm in raw coils, as val_* does.

Drives the real ``_compute_training_metrics`` / ``_training_metric_inputs`` of
``DiffusionTrainingStrategy`` under the coil_agnostic arm's own settings, on synthetic
4-coil k-space (no model is built). The same pair served whitened, with its
``coil_unwhitener``, must score what it scores raw, SENSE maps included.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.core.metrics.computer import ValidationMetricsComputer
from spectramr.core.metrics.types import MetricSpec, ValidationMetricsConfig
from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils, zca_whitener
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    UNWHITENER_KEY,
    batch_unwhitener,
)

from ._diffusion_source import patch_everywhere

_ARM = "experiments/inprogress/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml"
_B, _C, _N = 2, 4, 16
_NAMES = ("psnr", "mae")


@pytest.fixture(scope="module")
def settings() -> TrainingSettings:
    root = Path(__file__).resolve().parents[5]
    return TrainingSettings.from_yaml(str(root / _ARM))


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
    target = _complex(_B, _C, _N, _N, seed=1)
    return {
        "target": target,
        "pred": target + 0.4 * _complex(_B, _C, _N, _N, seed=2),
        "maps": unit_coil_rss(_complex(_B, _C, _N, _N, seed=4)),
    }


def _whitened_case() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    whiten, unwhiten = zca_whitener(_sigma())
    raw = _raw_case()
    case = {k: whiten_coils(v, whiten) for k, v in raw.items()}
    case["maps"] = unit_coil_rss(case["maps"])  # estimated on whitened k-space: unit(W S)
    return case, unwhiten.expand(_B, _C, _C).clone()


def _identity() -> torch.Tensor:
    """The raw case's unwhitener: the arm whitens, so its stash is never empty."""
    return torch.eye(_C, dtype=torch.complex64).expand(_B, _C, _C).clone()


def _host(settings: TrainingSettings, case: dict, unwhitener: torch.Tensor | None) -> MagicMock:
    host = MagicMock()
    host.config = settings
    host._is_cold_diffusion = MagicMock(return_value=True)
    host._train_metric_latent = None
    host._train_metric_scale = torch.tensor([2.0, 0.5])
    # The training step's stash, through the validation owner; None is a missing stash.
    host._train_metric_unwhitener = (
        batch_unwhitener({UNWHITENER_KEY: unwhitener}, settings) if unwhitener is not None else None
    )
    host._select_batch_compatible_smaps = lambda b: case["maps"][:b]
    for name in ("_training_metric_inputs", "_training_metric_smaps"):
        setattr(host, name, MethodType(getattr(DiffusionTrainingStrategy, name), host))
    for name in ("_metric_transform_views", "_score_training_views", "_compute_training_metrics"):
        setattr(host, name, MethodType(getattr(MetricsMixin, name), host))
    host._training_metrics_due = MetricsMixin._training_metrics_due
    host.training_metrics_computer = ValidationMetricsComputer(
        config=ValidationMetricsConfig(metrics=[MetricSpec.from_name(n) for n in _NAMES])
    )
    return host


def _train_metrics(settings: TrainingSettings, case: dict, unwhitener) -> dict[str, float]:
    host = _host(settings, case, unwhitener)
    out = host._compute_training_metrics(
        pred=_interleaved(case["pred"]),
        target=_interleaved(case["target"]),
        config=settings,
        current_step=1,
    )
    return {k: float(v) for k, v in out.items()}


def test_the_arm_whitens_and_scores_through_the_sense_adjoint(settings) -> None:
    """The premise: without it the comparison below could pass on an identity basis."""
    assert settings.data.coils.whitening.enabled is True
    assert settings.metrics.transform == "ifft_sense_adjoint"


def test_train_metric_inputs_are_in_the_raw_basis(settings) -> None:
    raw = _raw_case()
    case, unwhitener = _whitened_case()
    raw_pred, raw_target, _ = _host(settings, raw, _identity())._training_metric_inputs(
        _interleaved(raw["pred"]), _interleaved(raw["target"])
    )
    pred, target, physical = _host(settings, case, unwhitener)._training_metric_inputs(
        _interleaved(case["pred"]), _interleaved(case["target"])
    )
    assert physical is True
    torch.testing.assert_close(pred, raw_pred, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(target, raw_target, atol=1e-4, rtol=1e-4)


def test_a_whitened_arm_trains_scoring_what_its_raw_coils_score(settings) -> None:
    raw = _train_metrics(settings, _raw_case(), _identity())
    case, unwhitener = _whitened_case()
    whitened = _train_metrics(settings, case, unwhitener)
    assert set(raw) == {f"train_{n}" for n in _NAMES}
    for name, value in raw.items():
        assert whitened[name] == pytest.approx(value, rel=1e-4, abs=1e-5), name


def test_planted_train_seam_that_skips_the_unwhitening_is_caught(settings, monkeypatch) -> None:
    patch_everywhere(monkeypatch, "to_raw_basis", lambda x, _u: x)
    raw = _train_metrics(settings, _raw_case(), _identity())
    case, unwhitener = _whitened_case()
    whitened = _train_metrics(settings, case, unwhitener)
    assert any(whitened[k] != pytest.approx(raw[k], rel=1e-3) for k in raw)


def test_planted_whitened_maps_are_caught(settings, monkeypatch) -> None:
    """Unwhitened k-space against whitened maps mixes bases in the SENSE combine."""
    patch_everywhere(monkeypatch, "maps_to_raw_basis", lambda maps, _u: maps)
    raw = _train_metrics(settings, _raw_case(), _identity())
    case, unwhitener = _whitened_case()
    whitened = _train_metrics(settings, case, unwhitener)
    assert any(whitened[k] != pytest.approx(raw[k], rel=1e-3) for k in raw)


def test_a_whitened_arm_without_a_stashed_unwhitener_raises(settings) -> None:
    """Rule 3: a missing stash must not score train_* in the whitened basis unseen."""
    case, _ = _whitened_case()
    host = _host(settings, case, None)
    with pytest.raises(ValueError, match="stashed no"):
        host._training_metric_inputs(_interleaved(case["pred"]), _interleaved(case["target"]))
    with pytest.raises(ValueError, match="stashed no"):
        host._training_metric_smaps(_B)

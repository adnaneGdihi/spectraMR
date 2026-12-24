"""The Stage A draw on two further production paths: a whitened arm, and a rung-less caller.

On a whitened arm the batches are the model basis; ``coil_unwhitener`` maps them, and the
members and the noise factor with them, to raw coils at the loader scale before the sampler
judge reads them. The hallucination diagnostic generates without a rung and reads only mu.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch

from spectramr.core.metrics.heldout_sampler_judge import COMPOSITE_NAME
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

from . import _residual_fixtures as fx
from ._diffusion_source import patch_noise_sigma_source
from .test_residual_calibration_whitened import UNWHITEN
from .test_residual_ensemble_validation import ENERGY, SPREAD, _generate, _host, _score

NAMES = ("psnr", *SPREAD, *ENERGY, COMPOSITE_NAME)


@pytest.fixture(autouse=True)
def _whitened_source(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_noise_sigma_source(monkeypatch, lambda config: "whitened")


def test_the_sampler_judge_scores_whitened_members_in_raw_coils(tmp_path: Path) -> None:
    """PLANTED: members left whitened read a spread far from 1 against raw repetitions; a noise
    factor left whitened fails A1's check against the raw repetitions' noise."""
    data = fx.batch()
    host = _host(tmp_path, data, names=NAMES, whitened=True)
    _generate(host, data)
    out = _score(host, data, NAMES, UNWHITEN.expand(fx.BATCH, -1, -1).contiguous())
    for name in (*SPREAD, *ENERGY, COMPOSITE_NAME):
        assert math.isfinite(out[f"val_{name}"]), name
    assert all(0.5 < out[f"val_{n}"] < 2.0 for n in SPREAD), [out[f"val_{n}"] for n in SPREAD]


def test_the_unwhitener_is_not_unitary_here() -> None:
    """The fixture's guard: an orthonormal U would make the planted mutants equivalent."""
    gram = UNWHITEN @ UNWHITEN.conj().T
    assert not torch.allclose(gram, torch.eye(2, dtype=gram.dtype), atol=0.1)
    assert abs(float(gram.diagonal().real.sum()) - 2) > 1


def test_the_hallucination_diagnostic_writes_its_index_under_a_residual(tmp_path: Path) -> None:
    """PLANTED: a rung-less caller must get mu, not a raise its try turns into "skipped"."""
    data = fx.batch()
    mock = _host(tmp_path, data)
    mock._generate_validation_prediction = MethodType(
        DiffusionTrainingStrategy._generate_validation_prediction, mock
    )
    mock._validation_events = 0  # first validation pass: the interval counts passes
    hallucination = SimpleNamespace(enabled=True, interval_validations=1, n_features=2)
    mock.config.validation.gates = SimpleNamespace(hallucination_test=hallucination)
    target = fx.interleaved(data["full"])
    out = DiffusionTrainingStrategy._maybe_hallucination_metrics(
        mock, target, target, torch.ones(fx.BATCH, dtype=torch.long), {"contrast": fx.CONTRASTS}, {}
    )
    assert "val_hallucination_preservation_index" in out
    mock.logging_service.log_warning.assert_not_called()

"""``training.enable_cudnn`` reaches the pipeline on every entry, not only ``train``.

``initialize_accelerator`` used to be the only writer of ``torch.backends.cudnn.enabled``,
and the ablation and fit entries call ``run_training_pipeline`` without it. Each test
drives one entry into the real pipeline and stops it at stage 0's seeding, before any model.
"""

from __future__ import annotations


import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from spectramr.pipelines.training.pipeline import seeding
from tests.unit.test_accelerator import restore_cudnn_flags  # noqa: F401  (fixture)
from tests.utils.minimal_settings import _FIXTURE_DIR, minimal_settings_for

MINIMAL_RECONSTRUCTION = _FIXTURE_DIR / "reconstruction.yaml"


class _StopError(Exception):
    pass


@pytest.fixture
def cudnn_at_stage0(monkeypatch, restore_cudnn_flags):  # noqa: F811
    seen: dict[str, bool] = {}

    def record(*args, **kwargs):
        seen["enabled"] = torch.backends.cudnn.enabled
        raise _StopError

    torch.backends.cudnn.enabled = True
    monkeypatch.setattr(seeding, "seed_libraries", record)
    return seen


def _settings_off():
    from spectramr.config.overrides import apply_overrides

    return apply_overrides(minimal_settings_for("reconstruction"), ["training.enable_cudnn=false"])


def test_ablation_entry_turns_cudnn_off(cudnn_at_stage0) -> None:
    from spectramr.pipelines.ablation import train_and_score

    with pytest.raises(_StopError):
        train_and_score(_settings_off())
    assert cudnn_at_stage0 == {"enabled": False}


def test_fit_entry_turns_cudnn_off(cudnn_at_stage0) -> None:
    from spectramr.pipelines.fit import fit

    loader = DataLoader(TensorDataset(torch.randn(2, 2, 8, 8)), batch_size=1)
    with pytest.raises(_StopError):
        fit(nn.Conv2d(2, 2, 3, padding=1), loader, config={"training": {"enable_cudnn": False}})
    assert cudnn_at_stage0 == {"enabled": False}

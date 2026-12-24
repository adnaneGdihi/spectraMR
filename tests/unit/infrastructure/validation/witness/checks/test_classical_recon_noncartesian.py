"""Planted violations of the rules for ``classical_recon`` on samples off the grid."""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.noncartesian_options import ROUTE
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.models.generators.classical_recon import solver_meta
from spectramr.models.generators.classical_recon_noncartesian import SAMPLES_ROUTE

DIR = "experiments/inprogress/reconstruction"
ARMS = ("gridding", "gridding_ramp", "cg_sense_nufft", "l1_wavelet_nufft")


def _defects(settings: TrainingSettings) -> list[str]:
    meta = solver_meta(settings.model.model_kwargs["method"])
    return [key for key, _ in crc.classical_recon_defects(settings, meta)]


@pytest.mark.parametrize("arm", ARMS)
def test_a_shipped_arm_meets_every_requirement(arm: str) -> None:
    assert _defects(TrainingSettings.from_yaml(f"{DIR}/{arm}_sms_t1_radial.yaml")) == []


def _changed(block: str, **update) -> TrainingSettings:
    settings = TrainingSettings.from_yaml(f"{DIR}/gridding_sms_t1_radial.yaml")
    part = getattr(settings, block).model_copy(update=update)
    return settings.model_copy(update={block: part})


@pytest.mark.parametrize(
    ("block", "update", "key"),
    [
        ("data", {"dataset_type": "m4raw"}, "data.dataset_type"),
        ("model", {"model_kwargs": {"method": "cg_sense"}}, "model.model_kwargs.method"),
        ("training", {"strategy_class": None, "training_mode": "reconstruction"}, "training.strategy_class"),
        ("model", {"out_channels": 32}, "model.out_channels"),
    ],
)  # fmt: skip
def test_planted_each_rule_turns_red(block: str, update: dict, key: str) -> None:
    assert _defects(_changed(block, **update)) == [key]


def test_planted_a_normalization_the_route_ignores_is_red() -> None:
    processing = TrainingSettings.from_yaml(f"{DIR}/gridding_sms_t1_radial.yaml").data.processing
    processing = processing.model_copy(update={"enable_kspace_normalization": True})
    key = "data.processing.enable_kspace_normalization"
    assert _defects(_changed("data", processing=processing)) == [key]


def test_the_model_names_the_loader_route() -> None:
    assert SAMPLES_ROUTE == ROUTE

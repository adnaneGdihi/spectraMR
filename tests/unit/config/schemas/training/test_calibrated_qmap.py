"""``training.calibrated_qmap``: the typed gain model and its refusals."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.calibrated_qmap import CalibratedQMapConfigSchema

GAINS = {"T1": 1.0, "T2": 1.8, "FLAIR": 0.6}
PRIOR = {
    "weight": 1.0,
    "T2": {"median": 4.2, "std_log": 0.16},
    "FLAIR": {"median": 0.51, "std_log": 0.287},
}


def test_a_projected_block_with_a_prior_loads() -> None:
    block = CalibratedQMapConfigSchema(
        gain_mode="projected", contrast_dropout=0.3, gain_ratio_prior=PRIOR
    )
    assert block.gain_ratio_prior.T2.median == 4.2 and block.contrast_dropout == 0.3


def test_a_calibrated_block_with_its_gains_loads() -> None:
    assert (
        CalibratedQMapConfigSchema(gain_mode="calibrated", series_gain=GAINS).series_gain == GAINS
    )


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({}, "gain_mode"),
        ({"gain_mode": "bounded"}, "gain_mode"),
        ({"gain_mode": "calibrated"}, "series_gain must name"),
        (
            {"gain_mode": "calibrated", "series_gain": {"T1": 1.0, "T2": 2.0}},
            "series_gain must name",
        ),
        ({"gain_mode": "calibrated", "series_gain": {**GAINS, "T2": 0.0}}, "> 0"),
        ({"gain_mode": "calibrated", "series_gain": GAINS, "gain_ratio_prior": PRIOR}, "projected"),
        ({"gain_mode": "projected", "series_gain": GAINS}, "series_gain applies"),
        ({"gain_mode": "projected", "contrast_dropout": 1.0}, "contrast_dropout"),
        ({"gain_mode": "projected", "contrast_dropout": -0.1}, "contrast_dropout"),
        (
            {
                "gain_mode": "projected",
                "gain_ratio_prior": {**PRIOR, "T2": {"median": 0.0, "std_log": 0.1}},
            },
            "median",
        ),
        (
            {
                "gain_mode": "projected",
                "gain_ratio_prior": {**PRIOR, "T2": {"median": 4.2, "std_log": 0.0}},
            },
            "std_log",
        ),
        ({"gain_mode": "projected", "gain_ratio_prior": {**PRIOR, "weight": 0.0}}, "weight"),
        ({"gain_mode": "projected", "gain_ratio_prior": {"T2": PRIOR["T2"]}}, "FLAIR"),
        ({"gain_mode": "projected", "gain_ratio_prior": {**PRIOR, "PD": PRIOR["T2"]}}, "PD"),
        ({"gain_mode": "projected", "dropout": 0.3}, "dropout"),
    ],
)
def test_a_malformed_block_is_refused(block: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        CalibratedQMapConfigSchema(**block)


def test_the_training_block_mounts_it() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    training = TrainingStrategyConfigSchema(calibrated_qmap={"gain_mode": "projected"})
    assert training.calibrated_qmap == CalibratedQMapConfigSchema(gain_mode="projected")


def test_a_legacy_placement_is_misplaced(tmp_path) -> None:
    """PLANTED: the build and the audit refuse a gain-model key left in model_kwargs."""
    from pathlib import Path

    import yaml

    from spectramr.config.settings import TrainingSettings

    root = Path(__file__).resolve().parents[5]
    arm = root / "experiments/inprogress/physics_driven/qmap_m4raw_projected_gain.yaml"
    raw = yaml.safe_load(arm.read_text())
    raw["training"]["calibrated_qmap"] = {"gain_mode": "projected"}
    raw["model"]["model_kwargs"] = {
        **(raw["model"].get("model_kwargs") or {}),
        "contrast_dropout": 0.0,
    }
    path = tmp_path / "both.yaml"
    path.write_text(yaml.safe_dump(raw))
    from spectramr.infrastructure.builders.model_kwarg_relocations import misplaced_model_kwargs

    misplaced = misplaced_model_kwargs(TrainingSettings.from_yaml(path))
    assert "moved to training.calibrated_qmap.contrast_dropout" in misplaced["contrast_dropout"]

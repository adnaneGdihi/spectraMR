"""The picker is chosen by name; what a name cannot use is refused."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.chain_picker import ChainPickerConfig, ContrastStepConfig
from spectramr.config.schemas.training.quality_matching import QualityMatchingConfig

QM: dict[str, Any] = {
    "axes": ["complex_gaussian"],
    "target": {"source": "literal", "attributes": ["ecfd"], "override": {"ecfd": 0.01}},
    "match_spacing": False,
}
STEP: dict[str, Any] = {
    "people": "people.json",
    "protocol": "hyperfine_rc8_axial",
    "contrast": "T1w",
}


def test_the_default_is_the_fixed_chain() -> None:
    assert QualityMatchingConfig(**QM).picker.name == "fixed"


@pytest.mark.parametrize(
    "picker",
    [
        {"name": "bandit"},
        {"name": "policy"},
        {"name": "search", "checkpoint": "w.pt"},
    ],
)
def test_a_picker_that_cannot_run_is_refused(picker: dict) -> None:
    with pytest.raises(ValidationError):
        ChainPickerConfig(**picker)


@pytest.mark.parametrize(
    "change",
    [
        {"picker": {"name": "search"}, "synthesise": False},
        {"contrast_step": STEP},
        {"picker": {"name": "search"}, "contrast_step": STEP | {"contrast": "flair"}},
        {"picker": {"name": "search"}, "axes": ["warp_drive"]},
        {
            "picker": {"name": "search"},
            "axes": [{"model": "modl_ulf", "checkpoint": "w.pt", "provides": ["contrast"]}],
        },
    ],
)
def test_refused_in_the_matching_block(change: dict) -> None:
    with pytest.raises(ValidationError):
        QualityMatchingConfig(**{**QM, **change})


def test_the_contrast_step_goes_with_a_per_volume_picker() -> None:
    cfg = QualityMatchingConfig(**QM, picker={"name": "search"}, contrast_step=STEP)
    assert cfg.contrast_step == ContrastStepConfig(**STEP)

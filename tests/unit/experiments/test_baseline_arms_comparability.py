"""The comparison baselines see the cohort's data, ladder, maps and validation, bin for bin.

Each baseline is compared with the cohort reference, ``experiment_11_attention_none``. Every block
that decides what the arm is shown and how it is graded must be equal; the one legitimate
difference, the data-consistency method, is asserted explicitly rather than ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from spectramr.infrastructure.validation.witness.checks import schedule_certification_common
from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    build_process_from_config,
)
from tests.utils.repo_scripts import skip_if_public_export

_COHORT = Path(__file__).resolve().parents[3] / "experiments" / "inprogress" / "kspace_filling"
_REFERENCE = _COHORT / "attention_shootout" / "experiment_11_attention_none.yaml"
_BASELINES = _COHORT / "baselines_regular"
_ARMS = (
    "baseline_e2e_varnet",
    "baseline_e2e_varnet_sme",
    "baseline_modl",
    "baseline_score_mri",
    "baseline_sense_ls_single_pass",
    "baseline_cs_l1_wavelet_single_pass",
)
#: One arm per backbone for the mask check; the others share their undersampling block.
_MASK_ARMS = (
    "baseline_e2e_varnet",
    "baseline_modl",
    "baseline_score_mri",
    "baseline_sense_ls_single_pass",
)
#: The cascading validation levels; each must be an exact rung of the ladder.
_LEVELS = (2.0, 8.0, 32.0)
_SHAPE = (256, 256)


def _load(path: Path) -> dict[str, Any]:
    skip_if_public_export("experiments/ does not ship")
    return yaml.safe_load(path.read_text())


def _arm(name: str) -> dict[str, Any]:
    return _load(_BASELINES / f"{name}.yaml")


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return _load(_REFERENCE)


@pytest.mark.parametrize("name", _ARMS)
@pytest.mark.parametrize("block", ["data", "undersampling", "validation"])
def test_block_equals_the_reference(name: str, block: str, reference: dict[str, Any]) -> None:
    assert _arm(name)[block] == reference[block], f"{name}: {block} differs from the reference"


@pytest.mark.parametrize("name", _ARMS)
def test_coil_maps_and_physics_equal_the_reference_except_the_dc_method(
    name: str, reference: dict[str, Any]
) -> None:
    arm, ref = _arm(name)["physics"], reference["physics"]
    assert arm["coil_processing"] == ref["coil_processing"]
    assert arm["coil_sensitivity"] == ref["coil_sensitivity"]
    assert arm["kspace"] == ref["kspace"]
    # Every baseline runs the generator's hard DC after its backbone; the cohort runs Wiener DC.
    assert arm["data_consistency"] == {**ref["data_consistency"], "method": "hard"}
    assert ref["data_consistency"]["method"] == "wiener_gain"


@pytest.mark.parametrize("name", _ARMS)
def test_the_horizon_has_one_owner_and_equals_the_reference(
    name: str, reference: dict[str, Any]
) -> None:
    arm = _arm(name)
    for doc in (arm, reference):
        assert "timesteps" not in doc["model"]["model_kwargs"]  # training.diffusion owns T
    assert (
        arm["training"]["diffusion"]["timesteps"] == reference["training"]["diffusion"]["timesteps"]
    )


def _rung_masks(doc: dict[str, Any]) -> dict[float, torch.Tensor]:
    # Cleared so the arm's process is built from its own config, not served from the memo.
    schedule_certification_common._PROCESS_MEMO.clear()
    process = build_process_from_config(doc)
    assert process is not None, "not a mask-cascade cold-diffusion arm"
    ladder = list(doc["undersampling"]["acceleration_range"])
    return {level: process.mask_at(ladder.index(level), _SHAPE) for level in _LEVELS}


@pytest.fixture(scope="module")
def reference_masks(reference: dict[str, Any]) -> dict[float, torch.Tensor]:
    return _rung_masks(reference)


@pytest.mark.parametrize("name", _MASK_ARMS)
def test_rung_masks_equal_the_reference_bin_for_bin(
    name: str, reference_masks: dict[float, torch.Tensor]
) -> None:
    masks = _rung_masks(_arm(name))
    for level in _LEVELS:
        assert masks[level].any() and not masks[level].all(), f"R={level}: degenerate mask"
        assert torch.equal(masks[level], reference_masks[level]), f"{name}: R={level} mask differs"

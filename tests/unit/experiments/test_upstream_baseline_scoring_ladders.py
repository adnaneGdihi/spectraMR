"""Each published baseline arm is scored on its own cohort reference's ladder, or on none.

The three M4Raw arms and their six fastMRI ports run ``UpstreamProcessStrategy``. An adapter
whose ``VALIDATION_MASK_SOURCE`` is ``cohort_ladder`` needs ``training.scoring_ladder`` equal to
its cohort reference arm's ``undersampling`` and timesteps; an ``own_ladder`` adapter must declare
none. The ladder is built here with the strategy's own builder, and every FDB port's rung mask
is checked against the termination condition of the authors' mask routine. Reads YAML and builds
masks on CPU; no model is built.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
import torch
from spectramr_baselines._fdb_mask import bridge_test_steps, check_bridge_feasible
from spectramr_baselines._normalization import plane_acceleration
from spectramr_baselines.cdiffmr import CDiffMRBaseline
from spectramr_baselines.fdb import FDBBaseline
from spectramr_baselines.shen2024 import Shen2024Baseline
from spectramr_baselines.strategy import ValidationMaskSource, build_scoring_ladder

from spectramr.config.settings import TrainingSettings
from spectramr.core.cascade_levels import resolve_cascade_levels
from tests.utils.repo_scripts import skip_if_public_export

_INPROGRESS = Path(__file__).resolve().parents[3] / "experiments" / "inprogress"
_REFERENCE = "attention_shootout/{prefix}experiment_11_attention_none.yaml"
_ADAPTERS = {
    "fdb": FDBBaseline,
    "shen2024": Shen2024Baseline,
    "cdiffmr": CDiffMRBaseline,
}
_COHORTS = {
    "kspace_filling": "",
    "kspace_filling_fastmri_brain": "fastmri_brain_",
    "kspace_filling_fastmri_knee": "fastmri_knee_",
}
_CASES = [
    (cohort, prefix, name) for cohort, prefix in _COHORTS.items() for name in sorted(_ADAPTERS)
]


def _settings(path: Path) -> TrainingSettings:
    skip_if_public_export("experiments/ does not ship")
    return TrainingSettings.from_yaml(str(path))


def _pair(cohort: str, prefix: str, name: str) -> tuple[TrainingSettings, TrainingSettings]:
    root = _INPROGRESS / cohort
    arm = _settings(root / f"{prefix}baseline_{name}.yaml")
    return arm, _settings(root / _REFERENCE.format(prefix=prefix))


def _source(name: str) -> ValidationMaskSource:
    return ValidationMaskSource(str(_ADAPTERS[name].VALIDATION_MASK_SOURCE))


@pytest.mark.parametrize(("cohort", "prefix", "name"), _CASES)
def test_the_ladder_is_the_cohort_references_or_absent(cohort: str, prefix: str, name: str) -> None:
    arm, ref = _pair(cohort, prefix, name)
    ladder = arm.training.scoring_ladder
    if _source(name) is ValidationMaskSource.OWN_LADDER:
        assert ladder is None, f"{cohort}/{name}: an own-ladder adapter declares a cohort ladder"
        return
    assert ladder.undersampling == ref.undersampling
    assert ladder.timesteps == ref.training.diffusion.timesteps
    assert arm.data.acquisition == ref.data.acquisition
    # `band` needs declared line counts; a measured acquisition is scored on the full grid.
    measured = ref.data.acquisition.acquired_pe_lines == "measured"
    assert ladder.support == ("full" if measured else "band")
    built = build_scoring_ladder(arm, "cpu")
    if cohort != "kspace_filling":
        # M4Raw FDB is scored at 2x only (its mask routine cannot finish at 8x/32x on 256).
        assert built.levels == resolve_cascade_levels(ref.validation)


@pytest.mark.parametrize("cohort", [c for c in _COHORTS if c != "kspace_filling"])
def test_every_fdb_port_level_is_feasible_for_the_authors_mask_routine(cohort: str) -> None:
    arm, _ = _pair(cohort, _COHORTS[cohort], "fdb")
    ladder = build_scoring_ladder(arm, "cpu")
    height, width = arm.data.sampling.patch_size[:2]
    kwargs = arm.model.model_kwargs
    kspace = torch.ones(1, 1, height, width, dtype=torch.complex64)
    for level, rung in zip(ladder.levels, ladder.rungs, strict=True):
        mask = ladder.masks(kspace, None, torch.tensor([int(rung.timestep)]))[0:1, 0:1]
        steps = bridge_test_steps(
            kwargs["bridge_steps"], kwargs["undersampling_rate"], plane_acceleration(mask)
        )
        assert plane_acceleration(mask) == Fraction(height * width, int(mask.sum()))
        check_bridge_feasible(mask[0, 0], steps, "singlecoil")
        assert steps > 0, level


def test_the_feasibility_check_refuses_the_m4raw_grid_at_8x() -> None:
    """Planted: on the 256 grid the same ladder's 8x mask is the one the M4Raw arm drops."""
    arm, _ = _pair("kspace_filling_fastmri_knee", "fastmri_knee_", "fdb")
    ladder = build_scoring_ladder(arm, "cpu")
    rung = ladder.rung(8)
    mask = ladder.masks(
        torch.ones(1, 1, 256, 256, dtype=torch.complex64), None, torch.tensor([int(rung.timestep)])
    )[0:1, 0:1]
    with pytest.raises(ValueError, match="cannot finish"):
        check_bridge_feasible(
            mask[0, 0], bridge_test_steps(1000, 2, plane_acceleration(mask)), "singlecoil"
        )

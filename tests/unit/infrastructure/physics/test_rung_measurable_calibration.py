"""Cohort validation maps read rung-measurable bins only: region refusal and core-in-mask check."""

from __future__ import annotations

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics import rung_measurable_calibration as rmc

pytestmark = pytest.mark.unit


def _doc(region: str | None, dataset_type: str = "m4raw") -> dict:
    estimation = {} if region is None else {"calibration_region": region}
    return {
        "data": {"dataset_type": dataset_type},
        "model": {"model_type": "kspace_cold_diffusion"},
        "workflow": {"cohort": "kspace_filling"},
        "physics": {"coil_processing": {"estimation": estimation}},
    }


class _Process:
    """A ladder whose guaranteed core is the centre ``side`` columns."""

    def __init__(self, side: int = 4) -> None:
        self.side = side

    def guaranteed_core_plane(self, shape, device):
        plane = torch.zeros(1, 1, *shape, device=device)
        c = shape[1] // 2
        plane[..., c - self.side // 2 : c + self.side // 2] = 1.0
        return plane


def _mask(keep: tuple[int, ...] = (6, 7, 8, 9), width: int = 16) -> torch.Tensor:
    mask = torch.zeros(2, 1, 1, width)
    mask[..., list(keep)] = 1.0
    return mask


_X = torch.zeros(2, 4, 16, 16)


@pytest.mark.parametrize("region", ["full_input_acs", None])
def test_cohort_arm_off_the_core_is_refused(region) -> None:
    assert rmc.cohort_region_defect(_doc(region)) is not None
    with pytest.raises(ConfigurationError, match="guaranteed_core"):
        rmc.require_rung_measurable_maps(_doc(region), _Process(), _X, None)


def test_non_cohort_arm_is_untouched() -> None:
    doc = _doc("full_input_acs")
    doc["model"]["model_type"] = "unet"
    del doc["workflow"]
    assert rmc.cohort_region_defect(doc) is None
    rmc.require_rung_measurable_maps(doc, _Process(), _X, _mask(keep=(0,)))


def test_fastmri_cohort_arm_off_the_core_is_refused() -> None:
    assert rmc.cohort_region_defect(_doc("full_input_acs", dataset_type="kspace")) is not None


def test_core_inside_the_rung_mask_passes() -> None:
    rmc.require_rung_measurable_maps(_doc("guaranteed_core"), _Process(), _X, _mask())


def test_planted_core_column_the_rung_drops_raises() -> None:
    # Column 9 of the core is dropped: 16 rows x 2 batch rows.
    with pytest.raises(RuntimeError, match="32 guaranteed-core bin"):
        rmc.require_rung_measurable_maps(
            _doc("guaranteed_core"), _Process(), _X, _mask(keep=(6, 7, 8))
        )


def test_count_is_exact_and_a_mismatched_mask_raises() -> None:
    core = _Process(side=4).guaranteed_core_plane((16, 16), "cpu")
    assert int(rmc.unmeasured_core_bins(core, _mask(keep=(7, 8)))) == 2 * 16 * 2
    with pytest.raises(RuntimeError, match="does not broadcast"):
        rmc.unmeasured_core_bins(core, torch.ones(2, 1, 1, 15))


def test_guaranteed_core_maps_equal_the_rung_masked_maps() -> None:
    """The law itself: under guaranteed_core the maps of x equal the maps of x * mask_r."""
    from spectramr.infrastructure.physics.calibration_core import estimate_conditioning_smaps

    class _Ladder(_Process):
        mask_type = "planted"

    config = {
        "physics": {
            "coil_processing": {
                "estimation": {
                    "calibration_region": "guaranteed_core",
                    "method": "power_iter",
                    "acs_size": 4,
                    "kernel_size": 3,
                }
            }
        }
    }
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, 16, 16, dtype=torch.complex64, generator=g)
    for keep in ((6, 7, 8, 9), (2, 6, 7, 8, 9, 13)):
        mask = torch.zeros(1, 1, 16, 16)
        mask[..., list(keep)] = 1.0
        full = estimate_conditioning_smaps(x, process=_Ladder(), config=config, log_scaled=False)
        rung = estimate_conditioning_smaps(
            x * mask, process=_Ladder(), config=config, log_scaled=False
        )
        torch.testing.assert_close(full, rung)

"""The ladder reports read only the host's rung tensors."""

import torch

from spectramr.models.diffusion.offgrid_ladder_reports import OffGridLadderReportsMixin


class _Host(OffGridLadderReportsMixin):
    acceleration_range = (2.0, 4.0, 4.0)
    total_units = 8
    units_per_rung = torch.tensor([4, 2, 2])
    sample_masks = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])


def test_ladder_and_inert_reports() -> None:
    host = _Host()
    assert host.describe_ladder((4, 4))[1] == (1, 4.0, 4.0, 2)
    assert host.inert_step_report() == [2]


def test_nesting_leak_report_flags_reacquired_samples() -> None:
    assert _Host().nesting_leak_report() == [{"timestep": 1, "reintroduced_samples": 1}]

import torch

from spectramr.infrastructure.physics.sampling import (
    DensityNestedKSpaceAccelerator,
    VariableDensityKSpaceAccelerator,
)
from spectramr.infrastructure.physics.sampling.center_floor import (
    centre_out_prefix,
    smallest_rung_budget,
)


def test_centre_out_prefix_keeps_nearest_with_lower_index_first_on_ties():
    radius = torch.tensor([3.0, 1.0, 1.0, 0.0, 2.0])
    kept = centre_out_prefix(torch.arange(5), radius, 3, 5)
    assert kept.tolist() == [False, True, True, True, False]


def test_smallest_rung_budget_is_the_top_rung_and_respects_the_floor():
    acc = VariableDensityKSpaceAccelerator(num_timesteps=4, max_acceleration=8.0)
    assert smallest_rung_budget(acc, 1024) == 128
    assert smallest_rung_budget(acc, 1024, floor=0.25) == 256


def test_guaranteed_core_lines_is_a_centred_band_within_the_budget():
    acc = DensityNestedKSpaceAccelerator(
        num_timesteps=4, max_acceleration=8.0, center_fraction=0.08, line_axis="y"
    )
    core = acc.guaranteed_core_lines(64, 64, torch.device("cpu"))
    idx = core.nonzero().flatten()
    assert 0 < idx.numel() <= 8 and bool(core[32])


def test_centre_out_prefix_orders_through_spectramr_io_ties_by_lower_index() -> None:
    import torch

    from spectramr.infrastructure.physics.sampling.center_floor import centre_out_prefix
    from tests.utils.select_spy import observe_select

    radius = torch.tensor([2.0, 1.0, 0.0, 1.0, 2.0, 1.0])
    with observe_select() as calls:
        kept = centre_out_prefix(torch.tensor([0, 1, 3, 4, 5]), radius, 3, 6)
    assert calls == ["select:argsort"]
    assert kept.nonzero().flatten().tolist() == [1, 3, 5]

"""What the nets of a thorax need of a slab, against the nets that patients get."""

import pytest

pytest.importorskip("spectramr_io.aorta_disease", reason="needs a spectramr_io with a thorax")

from spectramr.config.schemas.data import scanner_twin_chest_nets as chest
from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
)


def _physics(**great):
    return ScannerTwinVesselPhysicsSchema(branching=True, great_vessels=great)


def test_the_reach_of_both_trees_holds_each_of_them():
    both = chest.reach_of(_physics(tree="both"))
    each = [chest.reach_of(_physics(tree=n)) for n in (chest.AORTA, chest.LUNGS)]
    assert both.cell_mm == min(r.cell_mm for r in each)
    assert both.low_mm == min(r.low_mm for r in each)
    assert both.high_mm == max(r.high_mm for r in each)


def test_the_age_moves_the_aorta_and_not_the_lungs():
    old, young = ({"age_years": [a, a]} for a in (85.0, 25.0))
    assert chest.reach_of(_physics(**old)) != chest.reach_of(_physics(**young))
    lungs = [chest.reach_of(_physics(tree=chest.LUNGS, **a)) for a in (old, young)]
    assert lungs[0] == lungs[1]


def test_the_nets_are_named_as_the_library_paints_them():
    assert list(chest.chest_nets(3)) == [chest.AORTA, chest.LUNGS]

"""The names that the parts of a net have in a configuration."""

import pytest

from spectramr.config.schemas.data.scanner_twin_vessel_nets import (
    NETS_OF,
    mean_nets,
    net_part,
    net_parts,
)


@pytest.mark.parametrize("anatomy", sorted(NETS_OF))
def test_every_part_that_is_offered_is_in_the_library_s_net(anatomy):
    nets = mean_nets(anatomy)
    assert tuple(nets) == NETS_OF[anatomy].nets
    for name in net_parts(anatomy):
        net, part = net_part(anatomy, name)
        assert part in nets[net].parts


def test_the_sides_of_a_neck_are_told_apart():
    assert net_part("neck", "carotid_left.internal") == ("carotid_left", "internal")
    assert net_part("abdomen", "aorta") == ("aorta", "aorta")
    assert len(set(net_parts("neck"))) == 6


def test_every_net_has_speeds_of_its_own():
    for nets, vessels, *_ in NETS_OF.values():
        assert set(nets) <= set(vessels)

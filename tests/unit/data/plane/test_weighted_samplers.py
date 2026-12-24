"""The samplers a queue visit accepts: the three stock classes, never a subclass."""

import pytest

import spectramr.data.plane as plane
from spectramr.data.plane.weighted_samplers import require_stock_sampler
from spectramr.data.plane_spec.errors import PlaneRefused


class _Mine(plane.WeightedSampler):
    pass


def test_only_the_stock_samplers_are_accepted():
    for sampler in (
        plane.UniformSampler(2),
        plane.WeightedSampler(2, "pm"),
        plane.LabelSampler(2, "seg"),
    ):
        require_stock_sampler(sampler)
    with pytest.raises(PlaneRefused, match="_Mine is not a supported queue sampler"):
        require_stock_sampler(_Mine(2, "pm"))

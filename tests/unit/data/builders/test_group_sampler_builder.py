"""The director-facing builder of ``data.sampling.group_balanced`` (SPEC-LIFECYCLE-001 F7)."""

import pytest
import torch

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.group_sampler_builder import (
    build_group_sampler,
    group_sampler_provenance,
    order_sampler_for,
)
from spectramr.data.group_sampler import GroupBalancedSampler


class _Tagged:
    def __init__(self, groups: list[int]) -> None:
        self._g = torch.tensor(groups)

    def __len__(self) -> int:
        return len(self._g)

    def group_indices(self) -> torch.Tensor:
        return self._g


_ON = DataConfigSchema(groups={"required_axes": ["site"]}, sampling={"group_balanced": True})


def test_the_default_builds_nothing() -> None:
    assert build_group_sampler(DataConfigSchema(), _Tagged([0, 1]), plan=SeedPlan(master=0)) is None
    assert order_sampler_for(None, "queue", _Tagged([0])) is None


def test_the_knob_builds_a_seeded_sampler_and_its_stamp() -> None:
    ds = _Tagged([0, 0, 0, 1])
    sampler = build_group_sampler(_ON, ds, plan=SeedPlan(master=9))
    assert isinstance(sampler, GroupBalancedSampler) and sampler.seed == 9
    assert group_sampler_provenance(sampler, ds) == {
        "group_balanced": True,
        "seed": 9,
        "num_samples": 4,
        "train_items_per_group": [3, 1],
    }


def test_the_queue_route_raises_naming_the_knob() -> None:
    sampler = build_group_sampler(_ON, _Tagged([0, 1]), plan=SeedPlan(master=0))
    with pytest.raises(ValueError, match=r"data\.sampling\.group_balanced"):
        order_sampler_for(sampler, "queue", _Tagged([0, 1]))


def test_a_served_length_other_than_the_weights_raises() -> None:
    sampler = build_group_sampler(_ON, _Tagged([0, 1]), plan=SeedPlan(master=0))
    assert order_sampler_for(sampler, "full_slice", [0, 1]) is sampler
    with pytest.raises(ValueError, match="index space"):
        order_sampler_for(sampler, "full_slice", [0, 1, 2])

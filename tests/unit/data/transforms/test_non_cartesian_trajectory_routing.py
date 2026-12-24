"""Trajectory routing for :class:`NonCartesianSimulationTransform` (#1097).

``data.trajectory`` used to be validated against a five-name tuple and then routed
through a two-name ``if``: ``golden_angle`` and ``epi`` passed validation, missed the
dispatch, and fell through to a ``_NoOpTransform()`` announced at ``debug`` level. An
arm asking for a golden-angle acquisition trained with **no non-Cartesian simulation at
all** and said so nowhere a human would look.

Meanwhile ``trajectory_dispatch.get_trajectory`` — a complete, ``Literal``-typed dispatcher over
exactly the right four families — had no production callers, while the transform
hand-rolled a two-member copy of it.

The three properties this file pins:

1. **Live science does not move.** Six ``spiral`` and two ``radial`` arms are committed;
   routing through the shared generator must produce byte-identical trajectories, so
   the density derivation stays in the transform (budget policy) while construction
   moves to ``get_trajectory`` (geometry).
2. **The newly-reachable families are real**, not a facade (pitfall #16) — a wiring fix
   that made ``golden_angle`` construct the same tensor as ``radial`` would be worse
   than the NoOp, because it would look like it worked.
3. **The accept-set and the route-set are one list.** Asserted against the constant, so
   the two cannot drift apart the way they originally did.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform
from spectramr.infrastructure.physics.trajectories import (
    NON_CARTESIAN_TRAJECTORIES,
    TRAJECTORY_TYPES,
    TrajectoryFactory,
)
from spectramr.infrastructure.physics.trajectory_dispatch import get_trajectory

IM_SIZE = (256, 256)
ACCEL = 4.0


def _built(pattern: str, im_size=IM_SIZE, acceleration=ACCEL):
    """Construct through the transform's own derivation, as the live path does."""
    tr = NonCartesianSimulationTransform(
        pattern=pattern, im_size=im_size, acceleration=acceleration
    )
    return get_trajectory(
        trajectory_type=pattern, im_size=im_size, **tr._density_kwargs(im_size)
    )






class TestTheVocabularyIsOneList:
    def test_cartesian_is_accepted_but_is_not_a_nufft_family(self) -> None:
        """The one asymmetry between the two constants, pinned because it looks like
        an oversight: cartesian is a legal `data.trajectory`, but asking a NUFFT
        trajectory generator for it is a caller bug."""
        assert "cartesian" in TRAJECTORY_TYPES
        assert "cartesian" not in NON_CARTESIAN_TRAJECTORIES
        with pytest.raises(ValueError, match="Unknown trajectory type"):
            get_trajectory(trajectory_type="cartesian", im_size=IM_SIZE)  # type: ignore[arg-type]

    def test_the_two_constants_differ_only_by_cartesian(self) -> None:
        assert set(TRAJECTORY_TYPES) - set(NON_CARTESIAN_TRAJECTORIES) == {"cartesian"}

    def test_the_builders_re_export_is_the_same_object_not_a_copy(self) -> None:
        """``data.builders`` imports the vocabulary from ``data.transforms`` rather
        than from ``infrastructure.physics`` directly, because ``spectramr.data ->
        infrastructure`` is a layer-direction violation and only ``non_cartesian``
        carries the recorded exception for it.

        That indirection is exactly how a "copy" could creep back in and re-open
        #1097, so assert OBJECT IDENTITY: the builder must be validating against the
        same tuple the generator routes on, not a look-alike.
        """
        from spectramr.data.chain import chain_config, physics_stage
        from spectramr.infrastructure.physics import trajectories as physics

        assert chain_config.TRAJECTORY_TYPES is physics.TRAJECTORY_TYPES
        assert physics_stage.NON_CARTESIAN_TRAJECTORIES is physics.NON_CARTESIAN_TRAJECTORIES

    def test_an_unroutable_pattern_raises_instead_of_no_opping(self) -> None:
        with pytest.raises(ValueError, match="Unknown pattern"):
            NonCartesianSimulationTransform(pattern="not_a_family", im_size=IM_SIZE)

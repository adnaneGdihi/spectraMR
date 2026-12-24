"""Build the ``data.sampling.group_balanced`` training order for the director (SPEC-LIFECYCLE-001 F7).

:func:`build_group_sampler` reads the tagged training split right after the route tagged it,
before the optional wrappers hide ``group_indices()``. :func:`order_sampler_for` hands the
sampler to one training route, refusing a route that would not honour an item order and a
served dataset whose length no longer matches the weights.
"""

from typing import Any

import torch

from spectramr.core.seeding import SeedPlan
from spectramr.data.group_sampler import (
    GroupBalancedSampler,
    LoaderRoute,
    require_order_sampler_route,
)

__all__ = ["build_group_sampler", "group_sampler_provenance", "order_sampler_for"]


def build_group_sampler(
    data_config: Any, train_ds: Any, *, plan: SeedPlan
) -> GroupBalancedSampler | None:
    """The group-balanced sampler over ``train_ds``, or ``None`` when the knob is off.

    ``train_ds`` is the split the route tagged with ``data.groups``. Cost: host-side, once
    per loader build; O(N) tensor ops over the group indices, no decode.
    """
    if not data_config.sampling.group_balanced:
        return None
    return GroupBalancedSampler(
        train_ds, required_axes=tuple(data_config.groups.required_axes), plan=plan
    )


def group_sampler_provenance(sampler: GroupBalancedSampler, train_ds: Any) -> dict[str, Any]:
    """The JSON stamp for ``split_provenance["group_sampler"]``: knob, seed, draws, group sizes."""
    counts = torch.bincount(train_ds.group_indices()).tolist()
    return {
        "group_balanced": True,
        "seed": sampler.seed,
        "num_samples": sampler.num_samples,
        "train_items_per_group": counts,
    }


def order_sampler_for(
    sampler: GroupBalancedSampler | None, route: LoaderRoute, served: Any
) -> GroupBalancedSampler | None:
    """``sampler`` for the training ``route`` that serves ``served``; ``None`` passes through.

    Raises ``ValueError`` on a route outside the accepted set, or when a wrapper changed the
    training length after the weights were built (the indices would address other items).
    """
    if sampler is None:
        return None
    require_order_sampler_route(route)
    if len(served) != sampler.num_items:
        raise ValueError(
            f"data.sampling.group_balanced: the served training set has {len(served)} items "
            f"but the group weights cover {sampler.num_items}; a dataset wrapper changed the "
            "index space after group tagging"
        )
    return sampler

"""Group-balanced training order for group DRO (SPEC-LIFECYCLE-001 F7).

Each training item is drawn with probability inversely proportional to the size of its
D12 group, so every group carries equal mass and a batch mixes groups. The group of each
item comes from the dataset's :meth:`GroupIndexed.group_indices` accessor, read once at
construction: no item is decoded to learn its group. ``multi_domain_loaders`` is not a substitute:
it yields one domain per step, and group DRO needs several groups in one batch.

The order is a function of ``(plan, epoch)``, is sharded across data-parallel ranks by
:meth:`GroupBalancedSampler.sharded`, and drops a resumed prefix through
:class:`~spectramr.data.resumable_sampler.SkipOnceMixin`, as
:class:`~spectramr.data.volume_blocked_sampler.VolumeBlockedSliceSampler` does.

Routes: the plane refuses ``group_balanced`` (no plane loader takes this order yet). A queue
route could not honour it: its outer loader iterates patches of the queue in order (``ResumableSequentialSampler``) and the
queue picks its subjects itself, so an item order would not reach the batch.

Out-of-vocabulary items (``group_index == -1``) raise. The vocabulary is built over the train
and validation records, so a training item outside it means the labels were built on other
records; weighting it zero would drop samples silently.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence
from typing import Literal, Protocol, runtime_checkable

import torch
from torch.utils.data import Sampler

from spectramr.config.schemas.enums import GroupAxis
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.resumable_sampler import SkipOnceMixin

__all__ = [
    "GROUP_BALANCED_ROUTES",
    "GroupBalancedSampler",
    "GroupIndexed",
    "LoaderRoute",
    "inverse_frequency_weights",
    "require_order_sampler_route",
]

#: The training-loader routes: the registered patch-source route names.
LoaderRoute = Literal["plain", "full_slice", "queue"]

#: The routes that accept an item-order sampler. ``queue`` is refused until its sampler
#: contract is shown to carry an item order into the batch.
GROUP_BALANCED_ROUTES: frozenset[str] = frozenset({"plain", "full_slice"})


@runtime_checkable
class GroupIndexed(Protocol):
    """A dataset that knows each item's ``group_index`` without loading the item."""

    def __len__(self) -> int: ...

    def group_indices(self) -> torch.Tensor:
        """``(N,)`` ``torch.long`` group index per item, ``-1`` outside the vocabulary."""
        ...


def inverse_frequency_weights(group_indices: torch.Tensor) -> torch.Tensor:
    """Per-item weight ``1 / (G * n_g)``: each of the ``G`` present groups sums to ``1 / G``.

    SPEC-LIFECYCLE-001 F7. ``G`` counts the groups that have items here, so a vocabulary
    group seen only in validation does not dilute the others. Tensor ops only (``bincount``,
    gather), no Python loop over items. The weights are ``float64`` and sum to 1.

    Raises:
        ValueError: ``group_indices`` is empty, not 1-D integer, or holds ``-1``.

    Cost: host-side, once per sampler construction; O(N), about 0.6 ms for 100k items on one CPU thread.
    """
    g = group_indices
    if g.ndim != 1 or g.numel() == 0 or g.dtype.is_floating_point or g.dtype is torch.bool:
        raise ValueError(
            f"group indices must be a non-empty 1-D integer tensor, got {g.dtype} {tuple(g.shape)}"
        )
    if bool((g < 0).any()):
        raise ValueError(
            "a training item has group_index -1 (outside the group vocabulary built over "
            "the train and validation records); weighting it zero would drop it silently"
        )
    counts = torch.bincount(g).to(torch.float64)
    # Divide per group, then gather: O(G) arithmetic instead of O(N).
    per_group = 1.0 / ((counts > 0).sum() * counts)
    return per_group.index_select(0, g)


def require_order_sampler_route(route: LoaderRoute) -> None:
    """Refuse ``data.sampling.group_balanced`` on a route outside :data:`GROUP_BALANCED_ROUTES`.

    SPEC-LIFECYCLE-001 F7.

    Raises:
        ValueError: ``route`` is ``queue`` (or unknown), naming the knob and the route.

    Cost: constant; once per loader build.
    """
    if route not in GROUP_BALANCED_ROUTES:
        raise ValueError(
            f"data.sampling.group_balanced: true is not applied on the {route!r} training "
            "route: the patch queue draws its own subjects, so an item order would not reach "
            "the batch. Train on whole slices (sampler type 'full') or remove the knob."
        )


class GroupBalancedSampler(SkipOnceMixin, Sampler[int]):
    """Draws ``num_samples`` indices per epoch with :func:`inverse_frequency_weights`.

    SPEC-LIFECYCLE-001 F7. With replacement, drawn from the ``group_sampler`` stream of ``plan`` at the epoch. Under data
    parallelism every rank draws the same global order and keeps ``order[rank::num_replicas]``
    (see :meth:`sharded`), so ranks are disjoint in draw position and equal in length, as
    ``DistributedSampler`` makes them. ``torch.multinomial`` caps the item count at 2**24.

    Cost: weights host-side once per construction; one ``torch.multinomial`` per epoch
    (about 20-60 ms for 100k items on one CPU thread).
    """

    def __init__(
        self,
        dataset: GroupIndexed,
        *,
        required_axes: Sequence[GroupAxis],
        plan: SeedPlan | None = None,
        num_samples: int | None = None,
    ) -> None:
        """Read ``dataset.group_indices()`` once and build the weights.

        SPEC-LIFECYCLE-001 F7. Raises ``ValueError`` on an empty ``required_axes`` or an
        out-of-vocabulary item, ``TypeError`` on a dataset without the accessor.
        Cost: host-side, once per run.
        """
        super().__init__()
        if not required_axes:
            raise ValueError(
                "GroupBalancedSampler needs a non-empty data.groups.required_axes: "
                "with no axis every item is in one group and nothing is balanced"
            )
        if not isinstance(dataset, GroupIndexed):
            raise TypeError(
                f"{type(dataset).__name__} has no group_indices(); tag it with data.groups first"
            )
        self._weights = inverse_frequency_weights(dataset.group_indices())
        total = len(self._weights) if num_samples is None else int(num_samples)
        if total < 1:
            raise ValueError(f"num_samples must be >= 1, got {total}")
        self._num_samples = total
        self._plan = SeedPlan(master=0) if plan is None else plan
        self._epoch = 0
        self._rank = 0
        self._num_replicas = 1

    @property
    def num_items(self) -> int:
        """Items the weights cover: the length of the dataset the indices address."""
        return len(self._weights)

    @property
    def seed(self) -> int:
        """The plan's master seed; epoch ``e`` draws from the ``group_sampler`` stream under it."""
        return self._plan.master

    @property
    def num_samples(self) -> int:
        """Draws per epoch over all ranks."""
        return self._num_samples

    def sharded(self, rank: int, num_replicas: int) -> GroupBalancedSampler:
        """The same draw restricted to ``rank``'s share of a ``num_replicas`` group."""
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank {rank} is outside a group of {num_replicas} replicas")
        shard = copy.copy(self)
        shard._rank, shard._num_replicas, shard._skip_next = int(rank), int(num_replicas), 0
        return shard

    def set_epoch(self, epoch: int) -> None:
        """Re-seed the draw for ``epoch`` (mirrors ``DistributedSampler.set_epoch``)."""
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        """``len(self)`` weighted draws for the current epoch, after any resumed skip."""
        generator = self._plan.generator(SeedStream.GROUP_SAMPLER, self._epoch)
        n = len(self) * self._num_replicas
        order = torch.multinomial(self._weights, n, replacement=True, generator=generator)
        return self._skipped(iter(order[self._rank :: self._num_replicas].tolist()))

    def __len__(self) -> int:
        """Per-rank draws: ``ceil(num_samples / num_replicas)``, ``num_samples`` on one process."""
        return -(-self._num_samples // self._num_replicas)

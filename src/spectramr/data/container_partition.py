"""Rank partitioning for :class:`~spectramr.data.volume_blocked_sampler.VolumeBlockedSliceSampler`."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

__all__ = ["partition_containers"]


def partition_containers(
    container_volumes: Sequence[Collection[str]],
    by_container: Mapping[int, Sequence[int]],
    num_replicas: int,
) -> list[list[int]]:
    """Split the containers across ranks, keeping volume-sharing containers together.

    Containers that share a volume are one connected component, and a component is
    placed on one rank so each volume is decoded by one process instead of N. The
    components go to ranks greedily, heaviest first, to balance sample counts. With
    fewer components than ranks that cannot give every rank work, so the split falls
    back to single containers: correct, at the price of some volumes being decoded on
    more than one rank.
    """
    count = len(container_volumes)
    if num_replicas == 1:
        return [list(range(count))]
    if count < num_replicas:
        raise ValueError(
            f"{count} container(s) cannot be split across {num_replicas} ranks; a rank "
            "would have nothing to visit and its peers would wait on it."
        )
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_owner: dict[str, int] = {}
    for container_idx, volumes in enumerate(container_volumes):
        for volume in volumes:
            other = first_owner.setdefault(volume, container_idx)
            parent[find(container_idx)] = find(other)
    groups: dict[int, list[int]] = {}
    for container_idx in range(count):
        groups.setdefault(find(container_idx), []).append(container_idx)
    units = list(groups.values())
    if len(units) < num_replicas:
        units = [[container_idx] for container_idx in range(count)]

    weight = lambda unit: sum(len(by_container.get(c, ())) for c in unit)  # noqa: E731
    shares: list[list[int]] = [[] for _ in range(num_replicas)]
    load = [0] * num_replicas
    for unit in sorted(units, key=lambda u: (-weight(u), u[0])):
        target = min(range(num_replicas), key=lambda r: (load[r], r))
        shares[target].extend(unit)
        load[target] += weight(unit)
    return [sorted(share) for share in shares]

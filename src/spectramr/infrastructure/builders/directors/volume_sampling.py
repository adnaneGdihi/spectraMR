"""Volume-order helpers of the data pipeline director: the container map and the blocked train sampler."""


def _container_volumes_or_none(dataset) -> list | None:
    """The per-container volume sets, or ``None`` when the concept does not apply.

    ``None`` for the ``central`` / ``volume`` modes, for ``npy_slice`` (samples are
    already independent 2-D files), and for any dataset not exposing the
    container/volume mapping.
    """
    volumes_fn = getattr(dataset, "container_volume_paths", None)
    index_map = getattr(dataset, "_index_map", None)
    if not callable(volumes_fn) or not index_map:
        return None
    volumes: list = list(volumes_fn())
    return volumes or None


def _build_slice_sampler(
    dataset, *, seed: int, expects_volume_order: bool = False
) -> object | None:
    """A :class:`~spectramr.data.volume_blocked_sampler.VolumeBlockedSliceSampler` for a slice-expanded
    dataset, else ``None``.

    ``None`` means "no special order needed" and the caller falls back to ordinary
    shuffling — the ``central`` / ``volume`` modes, ``npy_slice`` (whose samples are
    already independent 2-D files with no volume to amortise), and any dataset that does
    not expose the container/volume mapping. That is a genuine not-applicable, not a
    silent degradation: the expensive order only exists for datasets whose samples share
    an expensive decode, and the sampler raises rather than skips when its own
    preconditions are violated.

    ``seed`` is required (``run.seed``) so no caller can fall back to the sampler's
    default and give every seed of a sweep the same epoch order.
    """
    container_volumes = _container_volumes_or_none(dataset)
    if container_volumes is None:
        if expects_volume_order:
            raise ValueError(
                f"{type(dataset).__name__} hides the container/volume mapping of the dataset "
                "under it, so the all_slices epoch order would silently fall back to a plain "
                "shuffle. Forward the mapping through the wrapper (spectramr.data.volume_map) "
                "or disable the wrapper."
            )
        return None
    index_map = dataset._index_map

    from spectramr.data.volume_blocked_sampler import VolumeBlockedSliceSampler

    # Read the budget off the dataset, which already resolved it from config. Re-reading
    # a module default here would let the sampler block for a budget the dataset's cache
    # does not actually have — the two must agree or the blocking buys nothing.
    return VolumeBlockedSliceSampler(
        index_map,
        container_volumes,
        max_resident_volumes=dataset._max_resident_volumes,
        shuffle=True,
        seed=int(seed),
    )

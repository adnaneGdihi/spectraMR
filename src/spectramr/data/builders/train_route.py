"""The train route and the request that carries the knobs the director resolved.

``TrainLoaderRequest`` holds the workers, pin, persistence, prefetch and shuffle the director
resolved, so a consumer never re-decides any of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["TrainLoaderRequest", "train_route"]


@dataclass(frozen=True)
class TrainLoaderRequest:
    """Everything a route needs to build the train loader; every value is already resolved."""

    config: Any
    data_config: Any
    dataset: Any
    loader_patch: Any
    num_workers: int
    pin_memory: bool
    persistent: bool
    prefetch: int
    shuffle: bool
    group_sampler: Any
    #: The plain route's epoch order (``None`` -> shuffle); called only on that route.
    slice_sampler: Callable[[], Any]
    #: The queue settings; ``None`` on the plain route, which never builds them.
    queue_config: Any = None


#: (dataset serves a plain loader, the queue would only re-serve whole slices) -> route.
_ROUTE_OF = {(True, False): "plain", (False, True): "full_slice", (False, False): "queue"}


def train_route(*, plain_loader: bool, full_slice: bool) -> str:
    """The train route: the dataset's plain loader, the whole-slice loader, or the patch queue."""
    try:
        return _ROUTE_OF[(bool(plain_loader), bool(full_slice))]
    except KeyError:
        raise ValueError("a plain-loader dataset has no whole-slice route to choose") from None

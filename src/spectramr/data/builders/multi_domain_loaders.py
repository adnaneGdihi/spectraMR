"""The loaders of a ``data.multi_domain`` run, built by spectramr_io over the per-domain loaders.

``build_balancer`` returns ``spectramr_io.MultiDomainLoader``, which interleaves the domains per
``data.multi_domain.balancing``:

- ``round_robin``: ``{"domain": name, "batch": batch}``, one domain per step, each domain visited
  ``round(weight)`` times per cycle (interleaved); an epoch is the longest loader times the cycle.
- ``stratified`` / ``concat``: ``{name: batch}`` with every domain per step, uniform weights only;
  an epoch is the shortest loader.
- ``domain_labelled``: two domains concatenated along the batch axis with a per-sample float32
  ``domain_label`` (1.0 for ``domains[0]``, 0.0 for ``domains[1]``); the source sets the epoch.
- ``federated_blocks``: each client's batches for ``local_epochs`` passes in turn, tagged
  ``federated_client`` and ``federated_block_end``; exposes ``block_length`` and ``client_sizes``.

``chained_domain_loader`` returns ``spectramr_io.ChainedDomainLoader``: each site's validation
loader in turn, calling ``on_site(name)`` before its first batch, and raising when iterated with
no ``on_site`` consumer. Unknown strategies and unreadable weights raise in the constructor.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType
from typing import Any

from spectramr.core import native_extension

__all__ = ["build_balancer", "chained_domain_loader"]


_SYMBOLS = ("MultiDomainLoader", "ChainedDomainLoader")


def _native() -> ModuleType:
    return native_extension.extension_for("data.multi_domain", _SYMBOLS)


def build_balancer(
    loaders: Mapping[str, Any],
    strategy: str = "round_robin",
    weights: Mapping[str, float] | None = None,
    local_epochs: int | None = None,
) -> Any:
    """The training loader of a multi-domain run, over ``loaders`` in declaration order."""
    return _native().MultiDomainLoader(loaders, strategy, weights, local_epochs)


def chained_domain_loader(loaders: Mapping[str, Any]) -> Any:
    """The per-site validation loader over ``loaders`` in declaration order."""
    return _native().ChainedDomainLoader(loaders)

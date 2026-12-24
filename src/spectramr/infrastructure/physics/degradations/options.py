"""Which keyword options a degradation reads, and the dispatch-time check that refuses the rest.

Most kernels name their options, so Python rejects a misspelt one. The legacy slice kernels below
take ``**kw`` and read it by name, which silently ignores anything else; their names are listed
here once.
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import TYPE_CHECKING, Any

from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
from spectramr.infrastructure.physics.degradations.spec import SliceKernel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from spectramr.infrastructure.physics.degradations.spec import DegradationSpec

__all__ = ["OPEN_KERNEL_OPTIONS", "UNREAD_OPTIONS", "check_options"]

# Names each ``**kw`` kernel reads from its catch-all, beyond its named parameters.
OPEN_KERNEL_OPTIONS: Mapping[str, frozenset[str]] = {
    "gibbs": frozenset({"truncation_fraction"}),
}

# Options a caller may expect to work that no registry degradation reads.
UNREAD_OPTIONS: Mapping[str, str] = {
    "external_b0_field": (
        "no registry degradation reads it; only the digital twin's B0 stage takes an external field"
    ),
}


@cache
def _accepted(name: str, kernel: Any) -> frozenset[str]:
    named = {
        p.name
        for p in inspect.signature(kernel).parameters.values()
        if p.kind is p.POSITIONAL_OR_KEYWORD
    }
    return frozenset(named | OPEN_KERNEL_OPTIONS[name]) - {"x", "theta", "seed"}


def check_options(spec: DegradationSpec, kwargs: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` for the first option ``spec`` would ignore or does not read."""
    for key in kwargs:
        if key in UNREAD_OPTIONS:
            raise ValueError(f"degradation {spec.name!r}: option {key!r}: {UNREAD_OPTIONS[key]}")
    if spec.name not in OPEN_KERNEL_OPTIONS:
        return
    impl = spec.implementations.get(AcquisitionMode.SLICE_2D)
    if not isinstance(impl, SliceKernel):
        return
    accepted = _accepted(spec.name, impl.kernel)
    unknown = sorted(set(kwargs) - accepted)
    if unknown:
        raise ValueError(
            f"degradation {spec.name!r}: unknown option(s) {unknown}; accepted: {sorted(accepted)}"
        )

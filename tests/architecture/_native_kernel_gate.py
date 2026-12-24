"""Measurement for the native-kernel gate: which slice axes are tagged, which are baselined.

``violations`` is pure (axes, tags and baselines in, messages out) so the planted tests can hand
it a broken tree; ``registry_state`` reads the live registry.
"""

from __future__ import annotations

from collections.abc import Mapping

from ._fitness_lib import BASELINE_DIR

DIR_NAME = "degradation_torch_slice_kernels"
FAMILIES = (
    "noise", "motion", "ghosting", "field", "resolution",
    "geometric", "transmit", "sequence", "sampling_sense", "partial_fourier",
)  # fmt: skip
HEADER = (
    "Slice axes whose 2-D registry kernel is still torch. Shrink-only: a family PR removes "
    "its axes as it tags them -- see tests/architecture/test_degradation_kernels_native.py"
)


def baseline_name(family: str) -> str:
    return f"{DIR_NAME}/{family}.txt"


def baseline_files() -> list[str]:
    return sorted(p.stem for p in (BASELINE_DIR / DIR_NAME).glob("*.txt"))


def registry_state() -> tuple[tuple[str, ...], dict[str, str | None], frozenset[str]]:
    """``(slice-capable axes, axis -> tag on its registered kernel, tags declared in-process)``."""
    from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY
    from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
    from spectramr.infrastructure.physics.degradations.native_call import (
        declared_native_axes,
        native_axis_of,
    )
    from spectramr.infrastructure.physics.degradations.registry_queries import (
        slice_capable_degradations,
    )
    from spectramr.infrastructure.physics.degradations.spec import SliceKernel

    axes = slice_capable_degradations()
    tags: dict[str, str | None] = {}
    for axis in axes:
        impl = DEGRADATION_REGISTRY[axis].implementations[AcquisitionMode.SLICE_2D]
        kernel = impl.kernel if isinstance(impl, SliceKernel) else impl
        tags[axis] = native_axis_of(kernel)
    return axes, tags, declared_native_axes()


def violations(
    axes: tuple[str, ...] | list[str],
    tags: Mapping[str, str | None],
    declared: frozenset[str],
    baselines: Mapping[str, set[str]],
) -> list[str]:
    """Every way the tags and the per-family baselines fail to partition the slice axes."""
    out: list[str] = []
    listed: dict[str, list[str]] = {}
    for family, names in baselines.items():
        for name in sorted(names):
            listed.setdefault(name, []).append(family)
            if name not in axes:
                out.append(f"{family}: baseline names {name!r}, which is not a slice axis")
    for axis in axes:
        tag = tags.get(axis)
        homes = listed.get(axis, [])
        if tag is not None and tag != axis:
            out.append(f"{axis}: its kernel is tagged for {tag!r}")
        if tag is None and not homes:
            out.append(f"{axis}: torch kernel, in no baseline file")
        if tag is not None and homes:
            out.append(f"{axis}: tagged native but still listed in {homes}")
        if len(homes) > 1:
            out.append(f"{axis}: listed in more than one baseline: {homes}")
    stray = sorted(set(declared) - {a for a, t in tags.items() if t is not None})
    if stray:
        out.append(f"declared native axes with no tagged registry kernel: {stray}")
    return out

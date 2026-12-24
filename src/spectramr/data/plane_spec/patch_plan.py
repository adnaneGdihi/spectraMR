"""The run's patch plan: what the loader samples, and what is cropped after the twin.

One plan per run, built by the data pipeline once the records are split, read by the
loader (transform chain and queue) and by the strategy, and stamped into provenance. The
frozen config keeps what was declared; the plan holds what was resolved from it.

- Without a digital twin, the loader samples ``patch_size`` and nothing is cropped later.
- With a twin, the loader serves whole slices (the largest one in the records; smaller
  ones are zero-padded and the twin runs them at native size), and a ``patch_size`` below
  the slice becomes a crop of every twin output, after the twin.
- ``patch_size: auto`` asks a resolver for the largest 2-D in-plane size that fits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AutoPatchResolver",
    "PatchPlan",
    "declared_patch_size",
    "largest_slice",
    "plan_patch",
    "record_hwd",
    "resolved_loader_patch",
    "twin_enabled",
]

#: ``slice (H, W)`` -> ``(chosen (H, W), the resolver's record)``.
AutoPatchResolver = Callable[[tuple[int, int]], tuple[tuple[int, int], Mapping[str, Any]]]


@dataclass(frozen=True)
class PatchPlan:
    """The resolved patch of a run (TorchIO spatial order, like ``patch_size``)."""

    #: What the transform chain pads to and the queue samples: ``(H, W, D)``.
    loader_patch: tuple[int, int, int]
    #: In-plane crop of every twin output, after the twin; ``None`` keeps the whole slice.
    post_twin_crop: tuple[int, int] | None
    #: ``"declared"`` or ``"auto"``.
    source: str
    #: The largest slice the loader serves, when known, and where it came from.
    slice_size: tuple[int, int] | None = None
    slice_source: str | None = None
    #: The auto resolver's record (budget, margin, probe), when ``source == "auto"``.
    auto: Mapping[str, Any] = field(default_factory=dict)
    #: A twin plan: slices smaller than the loader patch are zero-padded, not dropped.
    pads_smaller_slices: bool = False
    #: ``data.sampling.kspace_truncation``: every slice is cut to this matrix first.
    kspace_truncation: tuple[int, int] | None = None
    #: ``data.sampling.patch_size`` as declared: ``(H, W, D)`` or ``"auto"``.
    declared_patch: tuple[int, int, int] | str | None = None
    #: ``data.sampling.slice_size`` as declared.
    declared_slice_size: tuple[int, int] | None = None

    def plan_record(self) -> dict[str, Any]:
        """The part decided by the config alone: what the plane spec hashes."""
        declared = self.declared_patch
        return {
            "patch_size": declared if isinstance(declared, str) else _listed(declared),
            "source": self.source,
            "pads_smaller_slices": self.pads_smaller_slices,
            "kspace_truncation": _listed(self.kspace_truncation),
            "declared_slice_size": _listed(self.declared_slice_size),
        }

    def resolution(self) -> dict[str, Any]:
        """The part resolved from the records or the host (slice size, ``auto``), decided at
        loader build."""
        return {
            "loader_patch": list(self.loader_patch),
            "post_twin_crop": _listed(self.post_twin_crop),
            "slice_size": _listed(self.slice_size),
            "slice_source": self.slice_source,
            "auto": dict(self.auto),
        }

    def record(self) -> dict[str, Any]:
        """Plain values for provenance: both parts."""
        return {**self.plan_record(), **self.resolution()}


def _listed(value: tuple[int, ...] | None) -> list[int] | None:
    return None if value is None else list(value)


def record_hwd(record: Mapping[str, Any]) -> tuple[int, int, int]:
    """(H, W, depth) of an index record, whose ``shape`` layout depends on the file kind.

    NIfTI manifests store ``[C, H, W, D]``; raw k-space indexes store ``[S, C, H, W]``
    (slice-leading), where depth is the leading axis.
    """
    shape = record["shape"]
    path = str(record.get("primary_path", ""))
    if len(shape) == 4 and path.endswith((".nii", ".nii.gz")):
        return shape[1], shape[2], shape[3]
    return shape[-2], shape[-1], shape[0]


def _record_hw(record: Any) -> tuple[int, int] | None:
    if not isinstance(record, Mapping):
        return None
    shape = record.get("shape")
    if not shape or len(shape) < 2:
        return None
    h, w, _d = record_hwd(record)
    return int(h), int(w)


def largest_slice(records: Iterable[Mapping[str, Any]]) -> tuple[int, int] | None:
    """The per-axis maximum in-plane size over ``records``; ``None`` if any lacks a shape."""
    sizes = [_record_hw(r) for r in records]
    if not sizes or any(s is None for s in sizes):
        return None
    return max(s[0] for s in sizes), max(s[1] for s in sizes)  # type: ignore[index]


def _slice(
    declared: tuple[int, int] | None, records: list[Mapping[str, Any]]
) -> tuple[tuple[int, int] | None, str | None]:
    recorded = largest_slice(records)
    if recorded is not None:
        if declared is not None and tuple(declared) != recorded:
            raise ValueError(
                f"data.sampling.slice_size {list(declared)} disagrees with the largest slice "
                f"the records carry, {list(recorded)}; drop slice_size or correct it"
            )
        return recorded, "records"
    if declared is not None:
        return (int(declared[0]), int(declared[1])), "declared"
    return None, None


def twin_enabled(settings: Any) -> bool:
    """Whether the run degrades through the digital twin (``physics.digital_twin.enabled``)."""
    physics = getattr(settings, "physics", None)
    return bool(getattr(getattr(physics, "digital_twin", None), "enabled", False))


def plan_patch(
    sampling: Any,
    *,
    twin: bool,
    records: Iterable[Mapping[str, Any]] = (),
    auto: AutoPatchResolver | None = None,
) -> PatchPlan:
    """Resolve ``data.sampling`` into the run's :class:`PatchPlan`.

    Raises:
        ValueError: A twin arm or ``patch_size: auto`` needs the slice size and neither
            the records nor ``data.sampling.slice_size`` give it; ``auto`` has no resolver.
    """
    slice_hw, slice_source = _slice(sampling.slice_size, list(records))
    truncation = sampling.kspace_truncation
    if truncation is not None:
        truncation = (int(truncation[0]), int(truncation[1]))
        if slice_hw is not None and (truncation[0] > slice_hw[0] or truncation[1] > slice_hw[1]):
            raise ValueError(
                f"data.sampling.kspace_truncation {list(truncation)} exceeds the largest slice "
                f"({list(slice_hw)} from {slice_source}); truncation only removes k-space"
            )
        slice_hw, slice_source = truncation, "kspace_truncation"
    declared = sampling.patch_size
    declared_kw = {
        "declared_patch": declared if declared == "auto" else tuple(int(v) for v in declared),
        "declared_slice_size": (
            None if sampling.slice_size is None else tuple(int(v) for v in sampling.slice_size)
        ),
    }
    needs_slice = twin or declared == "auto"
    if needs_slice and slice_hw is None:
        why = "a digital-twin arm serves whole slices" if twin else "patch_size: auto"
        raise ValueError(
            f"{why}, and the data records carry no shape to size them; declare "
            "data.sampling.slice_size: [H, W], the largest acquired slice"
        )
    record: Mapping[str, Any] = {}
    if declared == "auto":
        if auto is None:
            raise ValueError("data.sampling.patch_size: auto needs a resolver; none was given")
        (ph, pw), record = auto(slice_hw)  # type: ignore[arg-type]
        depth = 1
    else:
        ph, pw, depth = (int(v) for v in declared)
    if not twin:
        return PatchPlan(
            (ph, pw, depth),
            None,
            "auto" if declared == "auto" else "declared",
            slice_hw,
            slice_source,
            record,
            kspace_truncation=truncation,
            **declared_kw,
        )
    sh, sw = slice_hw  # type: ignore[misc]
    crop = (min(ph, sh), min(pw, sw)) if (ph < sh or pw < sw) else None
    return PatchPlan(
        (max(ph, sh), max(pw, sw), depth),
        crop,
        "auto" if declared == "auto" else "declared",
        slice_hw,
        slice_source,
        record,
        pads_smaller_slices=True,
        kspace_truncation=truncation,
        **declared_kw,
    )


def declared_patch_size(sampling: Any, reader: str) -> Any:
    """``sampling.patch_size`` for a reader that needs a size before the run plans one.

    Raises:
        ValueError: The patch is ``auto``, which only the run's patch plan resolves, and
            ``reader`` does not read the plan.
    """
    patch = getattr(sampling, "patch_size", None)
    if patch == "auto":
        raise ValueError(
            f"data.sampling.patch_size: auto is resolved by the run's patch plan, which "
            f"{reader} does not read; declare data.sampling.patch_size for this arm"
        )
    return patch


def resolved_loader_patch(sampling: Any, planned: Any = None) -> Any:
    """The patch the loader samples: the plan's when given, else the declared one.

    Raises:
        ValueError: ``patch_size: auto`` reached a loader built without a patch plan.
    """
    if planned is not None:
        return tuple(int(v) for v in planned)
    if sampling.patch_size == "auto":
        raise ValueError(
            "data.sampling.patch_size: auto is resolved by the run's patch plan "
            "(DataPipelineDirector); this loader was built without one"
        )
    return sampling.patch_size

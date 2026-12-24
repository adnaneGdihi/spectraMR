"""The ``patches`` section of a digital-twin arm: its loader patch is the slice, not the declared patch.

Owner: ``data.plane_spec.patch_plan.plan_patch``. A declared ``data.sampling.slice_size`` is hashed
(the records' largest slice must agree, ``plan_patch`` raises); an undeclared one is sized by the
manifest records at loader build and stays out of the digest. A twin transform
(``apply_as_transform``) is built at the slice size, so it must declare it.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.patch_plan import PatchPlan, plan_patch

__all__ = ["loader_patch", "twin_patches"]


def loader_patch(patch: dict[str, Any]) -> tuple[int, ...]:
    """The patch the chain pads to and the collate reads: a twin arm's slice, else the declared one."""
    return tuple(patch.get("loader_patch") or patch["plan"]["patch_size"])


def _undeclared_slice_plan(sampling: Any) -> dict[str, Any]:
    """``plan_patch(twin=True).plan_record()`` for a slice the records will size: the config-decided
    part is the same, so the digest does not change when the manifests do."""
    declared = tuple(int(v) for v in sampling.patch_size)
    truncation = sampling.kspace_truncation
    return PatchPlan(
        declared, None, "declared", declared_patch=declared, pads_smaller_slices=True,
        kspace_truncation=None if truncation is None else (int(truncation[0]), int(truncation[1])),
    ).plan_record()  # fmt: skip


def twin_patches(settings: Any, sampling: Any, patch_plan: PatchPlan | None) -> dict[str, Any]:
    twin = settings.physics.digital_twin
    if twin.apply_as_transform and not twin.transform_degradation_only:
        raise PlaneRefused(
            "chain", "DigitalTwinDegradation", "transform_degradation_only",
            "marker embedding and the coil-map RSS path are not ported",
        )  # fmt: skip
    if sampling.slice_size is None:
        if twin.apply_as_transform:
            raise PlaneRefused(
                "patches", "digital_twin", "slice_size",
                "a twin transform is built at the slice size: declare data.sampling.slice_size: "
                "[H, W], the largest acquired slice (scripts/cluster/native_validation/"
                "twin_largest_slice.py prints it)",
            )  # fmt: skip
        return {"plan": _undeclared_slice_plan(sampling)}
    plan = plan_patch(sampling, twin=True)
    if patch_plan is not None and patch_plan.loader_patch != plan.loader_patch:
        raise PlaneRefused(
            "patches", "digital_twin", "slice_size",
            f"the director planned loader patch {list(patch_plan.loader_patch)}, not the "
            f"declared slice's {list(plan.loader_patch)}",
        )  # fmt: skip
    return {"plan": plan.plan_record(), "loader_patch": list(plan.loader_patch)}

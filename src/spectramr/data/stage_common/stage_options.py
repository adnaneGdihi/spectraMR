"""Constructor checks of stages, shared by the plane stage and its torchio twin: each function
validates the options with the owner's messages and returns the attributes both classes set."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from spectramr.data.plane_spec.pe_layout import check_pe_axis
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler

#: Groups ``JointKSpaceImageRotation`` draws from.
SUPPORTED_GROUPS = ("SO2", "SE2")


class GridGroup(StrEnum):
    """Grid-exact image-space group elements; a continuous rotation is not a member."""

    FLIP_PE = "flip_pe"
    FLIP_RO = "flip_ro"
    ROT90 = "rot90"
    SHIFT = "shift"


def sim2rank_theta_range(theta: float | Sequence[float]) -> tuple[float, float]:
    """``Sim2RankDegradationTransform``'s ``theta`` as ``(lo, hi)``; a scalar is ``(t, t)``."""
    bounds = (theta, theta) if isinstance(theta, int | float) else tuple(theta)
    if len(bounds) != 2 or not (0.0 <= float(bounds[0]) <= float(bounds[1]) <= 1.0):
        raise ValueError(
            "sim2rank_degradation: theta must be a value or a (lo, hi) range in [0, 1]; "
            f"got {theta!r}"
        )
    return float(bounds[0]), float(bounds[1])


def joint_rotation_options(
    angle_distribution: str,
    num_samples: int,
    group: str,
    max_shift_px: int,
    seed: int | None,
    run_seed: int | None,
    include_keys: Sequence[str],
) -> dict[str, Any]:
    """``JointKSpaceImageRotation``'s attributes; raises on an unsupported distribution or group."""
    if angle_distribution != "uniform":
        raise ValueError(
            f"Unsupported angle_distribution '{angle_distribution}'. Only 'uniform' is implemented."
        )
    if group not in SUPPORTED_GROUPS:
        raise ValueError(f"Unsupported group '{group}'. Expected one of {SUPPORTED_GROUPS}.")
    return {
        "angle_distribution": angle_distribution,
        "num_samples": int(num_samples),
        "group": group,
        "max_shift_px": int(max_shift_px),
        "seed": seed,
        "run_seed": run_seed,
        "include_keys": tuple(include_keys),
    }


def qmap_ulf_options(
    b0_source: float,
    b0_target: float,
    rho_map: str,
    t1_map: str,
    t2_map: str,
    output_image: str,
    render_target: bool,
    target_image: str,
    beta: float,
    gamma_t2: float,
    tr: float,
    te: float,
    enable_noise: bool,
    enable_emi: bool,
    enable_gnl: bool,
    enable_maxwell: bool,
    run_seed: int | None,
) -> dict[str, Any]:
    """``SimulateULFFromQMaps``' attributes; raises on a non-positive field strength."""
    for _name, _value in (("b0_source", b0_source), ("b0_target", b0_target)):
        if _value <= 0:
            raise ValueError(f"{_name} must be > 0 Tesla; got {_value!r}")
    return {
        "b0_source": float(b0_source),
        "b0_target": float(b0_target),
        "rho_map": rho_map,
        "t1_map": t1_map,
        "t2_map": t2_map,
        "output_image": output_image,
        "render_target": bool(render_target),
        "target_image": target_image,
        "beta": float(beta),
        "gamma_t2": float(gamma_t2),
        "tr": float(tr),
        "te": float(te),
        "enable_noise": bool(enable_noise),
        "enable_emi": bool(enable_emi),
        "enable_gnl": bool(enable_gnl),
        "enable_maxwell": bool(enable_maxwell),
        "run_seed": run_seed,
    }


def operator_consistent_options(
    groups: Sequence[GridGroup | str],
    noise_sampler: M4RawNoiseSampler | None,
    sigma: float | None,
    *,
    pe_axis: str,
    kspace_keys: Sequence[str],
    source_key: str | None,
    max_shift: int,
    run_seed: int | None,
) -> dict[str, Any]:
    """``OperatorConsistentAugmentation``'s attributes, the default noise sampler and
    ``_noise_scale`` included; raises on the owner's refusals."""
    if not groups:
        raise ValueError("groups must name at least one grid element.")
    if sigma is None or sigma <= 0.0:
        raise ValueError(f"sigma is required and must be > 0 (raw k-space units), got {sigma}.")
    grid_groups = tuple(GridGroup(g) for g in groups)
    if max_shift < (1 if GridGroup.SHIFT in grid_groups else 0):
        raise ValueError(f"max_shift must be >= 1 when 'shift' is a group, got {max_shift}.")
    keys = tuple(kspace_keys)
    source = keys[0] if source_key is None else source_key
    if not keys or source not in keys:
        raise ValueError(f"source_key {source!r} must be one of kspace_keys {keys}.")
    checked_pe_axis = check_pe_axis(pe_axis)
    sampler = M4RawNoiseSampler() if noise_sampler is None else noise_sampler
    return {
        "groups": grid_groups,
        "kspace_keys": keys,
        "source_key": source,
        "pe_axis": checked_pe_axis,
        "noise_sampler": sampler,
        "sigma": float(sigma),
        "max_shift": int(max_shift),
        "run_seed": run_seed,
        "_noise_scale": float(sigma) / sampler.mean_variance**0.5,
    }

"""The one map from an accelerator's declared kwargs to ``spectramr_io.masks`` params and schedule."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.native_extension import extension_submodule

#: Names read off ``spectramr_io.masks``; a build without them raises here, at import.
_SYMBOLS = ("cascade", "timestep_masks", "backend")
masks = extension_submodule("the k-space mask families", "masks")
if _missing := [name for name in _SYMBOLS if not hasattr(masks, name)]:
    raise ImportError(f"the installed spectramr_io.masks lacks {_missing}; rebuild spectramr_io.")


@dataclass(frozen=True)
class NativeSpec:
    """What ``masks.cascade`` / ``masks.timestep_masks`` take for one accelerator."""

    family: str
    params: dict[str, Any]
    schedule: dict[str, Any]
    seed: int


def _core(acc: Any) -> float:
    return acc._guaranteed_core_fraction(acc.center_fraction)


#: Native family name -> params of an accelerator. Keyed by ``type(acc).native_family``.
_PARAMS: dict[str, Callable[[Any], dict[str, Any]]] = {
    "random_cartesian": lambda a: {"core_fraction": _core(a)},
    "linear": lambda a: {"core_fraction": _core(a)},
    "nested": lambda a: {"core_fraction": a._guaranteed_core_fraction(a.center_fraction or 0.0)},
    "uniform_cartesian": lambda a: {"line_axis": a.line_axis, "center_fraction": a.center_fraction},
    "variable_density_1d": lambda a: {
        "line_axis": a.line_axis,
        "center_fraction": a.center_fraction,
        "density_power": a.density_power,
    },
    "variable_density_2d_gaussian": lambda a: {
        "core_fraction": _core(a),
        "sigma_scaling": a.sigma_scaling,
    },
    "variable_density": lambda a: {"core_fraction": _core(a), "density_power": a.density_power},
    "density_nested": lambda a: {
        "line_axis": a.line_axis,
        "core_fraction": a.core_fraction,
        "density_power": a.density_power,
    },
    "variable_density_cava": lambda a: {"center_fraction": a.center_fraction},
    "partial_fourier": lambda a: {
        "line_axis": a.line_axis,
        "pf_fraction": a.pf_fraction,
        "center_fraction": a.center_fraction,
    },
    # The disc follows the schedule alone: a centre fraction above a rung's no longer caps it.
    "low_pass": lambda a: {},
    "radial": lambda a: {"center_fraction": a.center_fraction},
    "spiral": lambda a: {
        "center_fraction": a.center_fraction,
        "num_turns": a.num_turns,
        "samples_per_arm": a.samples_per_arm,
    },
    "poisson_disk": lambda a: {
        "center_fraction": a.center_fraction,
        "min_radius": a.min_radius,
        "min_density": a.min_density,
        "max_density": a.max_density,
    },
    "multi_mask": lambda a: {"center_fraction": a.center_fraction},
    # No path -> the native family raises; there is no random fallback.
    "learned_pattern": lambda a: {"pattern_path": a.pattern_path} if a.pattern_path else {},
}


def is_native(accelerator: Any) -> bool:
    """Whether ``accelerator`` draws through ``spectramr_io.masks`` ."""
    return getattr(type(accelerator), "native_family", None) is not None


def native_spec(accelerator: Any) -> NativeSpec:
    """The native family, params, ladder and seed of ``accelerator``, read live from its attributes."""
    family = getattr(type(accelerator), "native_family", None)
    if family is None:
        raise TypeError(f"{type(accelerator).__name__} has no native mask family.")
    schedule = {
        "acceleration_schedule": accelerator.acceleration_schedule,
        "num_timesteps": int(accelerator.num_timesteps),
        "max_acceleration": float(accelerator.max_acceleration),
        "base_acceleration": float(accelerator.base_acceleration),
        "schedule_power": float(accelerator.schedule_power),
        "acceleration_range": [float(r) for r in accelerator.acceleration_range]
        if accelerator._acceleration_range_explicit
        else None,
        "min_center_fraction": getattr(
            accelerator, "declared_min_center_fraction", accelerator.min_center_fraction
        ),
    }
    seed = accelerator.seed
    return NativeSpec(
        family, _PARAMS[family](accelerator), schedule, 0 if seed is None else int(seed)
    )


def native_mask(
    self: Any,
    kspace_shape: tuple[int, ...],
    timestep: int,
    device: torch.device = torch.device("cpu"),  # noqa: B008
) -> torch.Tensor:
    """``(channels, H, W)`` bool mask of one timestep: the shared ``get_acceleration_mask`` of the native families."""
    channels, height, width = self._unpack_shape(kspace_shape)
    spec = native_spec(self)
    mask = masks.timestep_masks(
        spec.family, spec.params, spec.schedule, [int(timestep)], seed=spec.seed,
        indices=[0], shape=(height, width), device=device, dtype=torch.bool,
    )  # fmt: skip
    return mask[0].expand(channels, -1, -1).contiguous()

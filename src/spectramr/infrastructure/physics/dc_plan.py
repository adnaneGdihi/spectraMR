"""Which data-consistency layer the k-space generator builds, in which noise basis, or why not.

The one owner (proven by ``verification/bend/construct/dc_selection``); ``build_dc_layer``
keeps only the constructor table, and the float knobs belong to the layer constructors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.coil_basis import NOISE_SIGMA_SOURCES
from spectramr.infrastructure.physics.data_consistency import (
    OFF_GRID_DC_METHODS,
    VALID_DC_METHODS,
)
from spectramr.infrastructure.physics.dc_settings import (
    ResolvedDC,
    canonical_dc_method,
    resolve_effective_dc,
)
from spectramr.infrastructure.physics.whitened_guard_dc import LOG_SCALED_REFUSAL
from spectramr.infrastructure.physics.wiener_signal import VALID_WIENER_FLOORS

#: Methods whose blend is defined on LINEAR k-space, so they need the arm's log1p flag
#: declared: every method but replacement (``hard``), which commutes with the compression.
LINEAR_DOMAIN_DC_METHODS: frozenset[str] = (VALID_DC_METHODS | OFF_GRID_DC_METHODS) - {"hard"}

#: The whitened guard's coil basis per noise source: whitened k-space clamps isotropically.
GUARD_NOISE_BASIS: dict[str, str] = {"committed": "committed", "whitened": "identity"}


@dataclass(frozen=True)
class DCPlan:
    """What the generator builds for data consistency.

    Attributes:
        layer: The ``dc_method`` whose layer the generator constructs; ``None`` when it builds none.
        basis: The whitened guard's noise basis; ``None`` for every other layer.
        backbone_owned: The backbone runs its own hard DC, so the generator builds no layer.
    """

    layer: str | None
    basis: str | None
    backbone_owned: bool = False


def _guard_plan(radius: bool, log_scaled: bool | None, sigma_source: str) -> DCPlan:
    if sigma_source not in GUARD_NOISE_BASIS:
        raise ValueError(
            "dc_method='whitened_guard' clamps in a known noise basis; set "
            f"physics.data_consistency.noise_sigma_source: {' or '.join(sorted(GUARD_NOISE_BASIS))}, "
            f"not {sigma_source!r}."
        )
    if not radius:
        raise ValueError("dc_method='whitened_guard' needs physics.data_consistency.guard_radius.")
    if log_scaled:
        raise ValueError(LOG_SCALED_REFUSAL)
    return DCPlan("whitened_guard", GUARD_NOISE_BASIS[sigma_source])


def dc_partition_defect(method: str | None, *, off_grid: bool) -> str | None:
    """Why ``method`` cannot run on this process's measurement, or ``None``.

    Grid methods pin Cartesian bins, which an off-grid process never measures; the
    off-grid methods enforce trajectory samples, which a grid process has none of.
    """
    if method in OFF_GRID_DC_METHODS and not off_grid:
        return (
            f"dc_method={method!r} enforces off-grid trajectory samples and this arm's "
            "forward process degrades on the Cartesian grid; declare a grid method "
            f"({', '.join(sorted(VALID_DC_METHODS))})."
        )
    if method in VALID_DC_METHODS and off_grid:
        return (
            f"dc_method={method!r} is a grid-domain data-consistency method and this arm's "
            "forward process acquires off-grid samples, where no Cartesian bin is a "
            f"measurement. Declare {' or '.join(sorted(OFF_GRID_DC_METHODS))}."
        )
    return None


def dc_layer_plan(
    resolved: ResolvedDC,
    *,
    backbone_owns_dc: bool,
    log_scaled: bool | None,
    guard_radius_declared: bool,
    target_channels_known: bool,
    sigma_source: str,
    backbone_type: str | None = None,
    wiener_learnable_beta: object = None,
    off_grid: bool = False,
    wiener_floor: object = None,
) -> DCPlan:
    """The DC layer and basis for ``resolve_effective_dc``'s answer, refusing what cannot run.

    Args:
        resolved: The arm's resolved DC settings (the default method already applied).
        backbone_owns_dc: The backbone pins the measured bins itself (hard DC inside it).
        log_scaled: ``data.processing.enable_log_scaling``; ``None`` when never declared.
        guard_radius_declared / target_channels_known: the guard radius / output width is set.
        sigma_source: ``physics.data_consistency.noise_sigma_source``; ``backbone_type`` is
            named in the backbone refusal only.
        wiener_learnable_beta: ``model_kwargs.wiener_learnable_beta``; ``None`` when absent.
        off_grid: the forward process degrades off the grid (``degrades_off_grid``).
        wiener_floor: ``model_kwargs.wiener_floor``; ``None`` when absent.

    Raises:
        ValueError: an unknown source or method, a blend with no log state, or a missing input.
        ConfigurationError: a method other than ``hard`` on a backbone that owns DC.
    """
    if sigma_source not in NOISE_SIGMA_SOURCES:
        raise ValueError(
            f"dc_noise_sigma_source={sigma_source!r} is not one of {sorted(NOISE_SIGMA_SOURCES)}."
        )
    if not resolved.enabled:
        return DCPlan(None, None)
    method = resolved.method
    if method not in VALID_DC_METHODS | OFF_GRID_DC_METHODS:
        raise ValueError(
            f"[KSpaceColdDiffusionGenerator] unknown dc_method={method!r}. Valid choices: "
            f"{sorted(VALID_DC_METHODS | OFF_GRID_DC_METHODS)} (or null / 'none' to disable model-internal DC "
            "entirely). The previous code silently fell through to SimpleDataConsistency "
            "which caused the experiment_11 'DC blob' regression."
        )
    if method in LINEAR_DOMAIN_DC_METHODS and log_scaled is None:
        raise ValueError(
            f"dc_method={method!r} blends on linear k-space but kspace_log_scaled was never "
            "declared; pass it from data.processing.enable_log_scaling."
        )
    defect = dc_partition_defect(method, off_grid=off_grid)
    if defect is not None:
        raise ValueError(defect)
    if backbone_owns_dc:
        # One owner: a second layer would act twice, and any other method is overridden.
        if method != "hard":
            raise ConfigurationError(
                f"backbone_type={backbone_type!r} runs its own hard data consistency, so "
                f"dc_method={method!r} cannot apply: the backbone pins the measured bins "
                "first. Declare dc_method: hard (physics.data_consistency.method) for this arm."
            )
        return DCPlan(None, None, backbone_owned=True)
    if wiener_learnable_beta is not None and not isinstance(wiener_learnable_beta, bool):
        raise ValueError(f"wiener_learnable_beta must be a bool, got {wiener_learnable_beta!r}.")
    if wiener_learnable_beta is not None and method != "wiener_gain":
        raise ValueError(
            f"wiener_learnable_beta is read only by dc_method='wiener_gain', not {method!r}."
        )
    if wiener_floor is not None and wiener_floor not in VALID_WIENER_FLOORS:
        raise ValueError(f"wiener_floor={wiener_floor!r} is not one of {sorted(VALID_WIENER_FLOORS)}.")
    if wiener_floor is not None and method != "wiener_gain":
        raise ValueError(f"wiener_floor is read only by dc_method='wiener_gain', not {method!r}.")
    if method == "whitened_guard":
        return _guard_plan(guard_radius_declared, log_scaled, sigma_source)
    if method == "target_aware_fsdc" and not target_channels_known:
        raise ValueError(
            "dc_method='target_aware_fsdc' needs target_channels (the output channel count)."
        )
    return DCPlan(method, None)


def dc_plan_from_kwargs(
    kwargs: Mapping[str, Any],
    *,
    backbone_owns_dc: bool,
    log_scaled: bool | None,
    target_channels_known: bool,
    backbone_type: str | None = None,
    off_grid: bool = False,
) -> DCPlan:
    """``dc_layer_plan`` over the generator's resolved constructor kwargs."""
    return dc_layer_plan(
        resolve_effective_dc(model_kwargs=kwargs),
        backbone_owns_dc=backbone_owns_dc,
        log_scaled=log_scaled,
        guard_radius_declared=kwargs.get("dc_guard_radius") is not None,
        target_channels_known=target_channels_known,
        sigma_source=str(kwargs.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE)),
        backbone_type=backbone_type,
        wiener_learnable_beta=kwargs.get("wiener_learnable_beta"),
        off_grid=off_grid,
        wiener_floor=kwargs.get("wiener_floor"),
    )


def reverse_dc_method(kwargs: Mapping[str, Any]) -> str:
    """The resolved ``dc_method`` the reverse loop applies, every "no DC" spelling as ``'none'``.

    ``use_dc: false`` keeps the declared method here: it removes the generator's layer, not the
    reverse loop's measurement pinning.
    """
    return canonical_dc_method(resolve_effective_dc(model_kwargs=kwargs).method)

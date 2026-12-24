"""Which PINN loss terms an arm enables: ``losses.pinn.enable_<term>`` or a loss-list entry."""

from __future__ import annotations

import math
from typing import Any

from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import (
    canonical_loss_name,
    listed_entries,
    listed_entry_kwargs,
)

#: PINN term -> the loss-list entry name that declares it (the registered loss).
TABLE_NAME = {
    "pde": "helmholtz_pde",
    "pinn_dc": "data_consistency",
    "magnitude_tv": "magnitude_tv",
    "unit_norm_coil": "unit_norm_coil",
}


def listed_state(losses: Any, term: str) -> bool | None:
    """``None`` without a list entry for ``term``, else whether every entry is enabled."""
    entries = listed_entries(losses, TABLE_NAME[term])
    return all(en for _, _, en in entries) if entries else None


def weight_keys(losses: Any) -> dict[str, str]:
    """Each term's weight-table key, the one its live weight and a ``loss_schedule`` use.

    A list entry keys a term by its registered name; ``losses.pinn.lambda_<term>`` keys it by
    the field's loss name, which differs for ``pinn_dc`` because the table carries no
    ``pinn_dc -> data_consistency`` alias.
    """
    return {
        term: name if listed_state(losses, term) is not None else canonical_loss_name(f"lambda_{term}")
        for term, name in TABLE_NAME.items()
    }


def term_enabled(losses: Any, term: str) -> bool:
    """A list entry enables ``term``; an explicit flag that contradicts it raises."""
    cfg = getattr(losses, "pinn", None)
    flag = f"enable_{term}"
    explicit = cfg is not None and flag in cfg.model_fields_set
    listed = listed_state(losses, term)
    if listed is not None:
        if explicit and bool(getattr(cfg, flag)) != listed:
            raise ValueError(
                f"losses.pinn.{flag}={getattr(cfg, flag)} contradicts the loss-list entry "
                f"'{TABLE_NAME[term]}' ({'enabled' if listed else 'disabled'}); drop one of the two."
            )
        return listed
    return bool(explicit and getattr(cfg, flag))


def require_enabled_term(losses: Any) -> None:
    """Raise when no PINN term is enabled: the objective would be identically zero."""
    if not any(term_enabled(losses, t) for t in TABLE_NAME):
        raise ValueError(
            "[PINN Strategy] no loss term is enabled; set losses.pinn.enable_<term> or add a "
            f"loss-list entry named one of {sorted(TABLE_NAME.values())}."
        )


#: Constructor arguments the strategy fixes, by registered loss name. lambda_dc=0.5 makes the
#: registered data-consistency loss equal the former inline mean of squared real/imaginary
#: residuals only for a binary mask with the measurement zero outside it.
FIXED_LOSS_KWARGS: dict[str, dict[str, Any]] = {"data_consistency": {"lambda_dc": 0.5}}


#: ``physics.pinn.pde_type`` values this strategy runs.
SUPPORTED_PDE_TYPES = ("laplace", "helmholtz")

_K_SQ_UNIT = (
    "k_sq is in coordinate^-2: the SIREN autograd path differentiates in [-1, 1] coordinates, so "
    "a wavenumber of k_pix rad/pixel on an N-pixel axis is k_sq = (k_pix * (N - 1) / 2)^2"
)


def require_pde_k_sq(pde_type: str, kwargs: dict[str, Any]) -> None:
    """``laplace`` needs ``k_sq`` 0; ``helmholtz`` needs a finite ``k_sq`` > 0 (else it is Laplace)."""
    k_sq = kwargs.get("k_sq", 0.0)
    if pde_type == "laplace" and k_sq != 0.0:
        raise ConfigurationError(
            f"helmholtz_pde kwargs k_sq={k_sq} makes the residual Helmholtz, but "
            f"physics.pinn.pde_type={pde_type!r} declares Laplace; set k_sq to 0 or declare "
            f"pde_type: helmholtz. ({_K_SQ_UNIT}.)"
        )
    if pde_type == "helmholtz" and not (math.isfinite(k_sq) and k_sq > 0.0):
        raise ConfigurationError(
            f"physics.pinn.pde_type='helmholtz' needs helmholtz_pde kwargs k_sq > 0 (got {k_sq}); "
            f"k_sq 0 is the Laplace residual, declare pde_type: laplace for it. ({_K_SQ_UNIT}.)"
        )


def build_term_losses(losses: Any, device: Any) -> tuple[dict[str, nn.Module], dict[str, dict[str, Any]]]:
    """Build each PINN term through the registry with its list entry's kwargs; also the kwargs used."""
    built: dict[str, nn.Module] = {}
    used: dict[str, dict[str, Any]] = {}
    for term, name in TABLE_NAME.items():
        used[term] = resolve_entry_kwargs(
            name, listed_entry_kwargs(losses, name), FIXED_LOSS_KWARGS.get(name)
        )
        built[term] = create_loss(name, **used[term]).to(device)
    return built, used

"""Why ``ClassicalRecon`` refuses its keywords, said without building it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.models.generators import classical_recon_items as items
from spectramr.models.generators import classical_recon_noncartesian as samples
from spectramr.models.generators import classical_recon_volumes as volumes
from spectramr.models.generators.classical_recon_frames import TemporalBasis, check_joint_images
from spectramr.models.generators.classical_recon_item_checks import item_parameters
from spectramr.models.generators.classical_recon_library import resolved_parameters, solver_meta
from spectramr.models.generators.classical_recon_scan import with_scan_parameters
from spectramr.models.generators.classical_recon_thermometry import drift_option
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
    KwargRefusal,
)

__all__ = ["constructor_refusals"]


def constructor_refusals(model_kwargs: Mapping[str, Any]) -> list[KwargRefusal]:
    """The first reason the constructor raises for ``model_kwargs``, if any."""
    try:
        meta = solver_meta(model_kwargs.get("method"))
        try:
            drift_option(meta, model_kwargs.get("drift_order"))
        except ValueError as exc:
            return [KwargRefusal(("drift_order",), str(exc))]
        params = model_kwargs.get("solver_params") or {}
        if model_kwargs.get("solver_items") is not None:
            items.refuse_options(meta, **{k: model_kwargs.get(k) for k in items.OPTIONS})
            item_parameters(meta, params)
            return []
        items.signal_statement(meta, model_kwargs.get("nonnegative_signal", False))
        check_joint_images(meta, model_kwargs.get("joint_images"))
        params = with_scan_parameters(meta, params, model_kwargs.get("scan_values"))
        geometry = model_kwargs.get("field_geometry")
        weighted = samples.density_weighted(meta, model_kwargs.get("density_weights", False))
        params = volumes.with_field_geometry(meta, params, geometry)
        resolved_parameters(meta, params, weighted)
        TemporalBasis.declared(model_kwargs.get("temporal_basis"), meta)
        volumes.volume_options(
            meta,
            model_kwargs.get("phase_rad_per_ppm"),
            model_kwargs.get("magnitude_weights", False),
        )
    except (ImportError, TypeError, ValueError) as exc:
        return [KwargRefusal(("method", "solver_params", *items.OPTIONS), str(exc))]
    return []

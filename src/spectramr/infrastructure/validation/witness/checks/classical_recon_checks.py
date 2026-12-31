"""Witness: a ``classical_recon`` arm gives its ``spectramr_io`` method what the method needs.

The method and its parameters are refused by the model's ``model_kwarg_refusals``; these are
the requirements only the whole config can answer.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.index.solver_items_index import ROUTE as ITEMS_ROUTE
from spectramr.infrastructure.solver_seats.build import declares_seats
from spectramr.infrastructure.solver_seats.fit_call import fit_data_defects
from spectramr.infrastructure.solver_seats.fit_rules import (
    fit_phase_defects,
    fit_scoring_defects,
    target_map_defects,
)
from spectramr.infrastructure.solver_seats.item_route import (
    item_route_defects,
)
from spectramr.infrastructure.solver_seats.masks import SAMPLINGS
from spectramr.infrastructure.solver_seats.requirements import (
    array_defects,
    axis_defects,
    map_defects,
    regime_defects,
    sampling_defects,
    scale_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_noncartesian import (
    samples_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_series import (
    series_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_twin import (
    twin_series_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_volume import (
    volume_defects,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject
from spectramr.models.generators.classical_recon_axes import KSPACE_SERIES, serves_images
from spectramr.models.generators.classical_recon_outputs import (
    COIL_RESOLVED,
    expected_out_channels,
    returns_maps,
    unscored_outputs,
)
from spectramr.models.generators.classical_recon_volumes import mask_is_region, solves_volume
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

_NAME = "classical_recon.requirements_met"
#: The scoring transforms that put prediction and k-space target in one image domain: for an
#: image, and for a method that returns the coils' k-space.
_SCORE_IMAGE = ("sense_magnitude", "sense_weighted_magnitude", "ifft_target_magnitude")
_SCORE_COILS = ("ifft_magnitude", "sense_magnitude", "sense_weighted_magnitude")


def classical_recon_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for every requirement of ``meta`` the config does not meet."""
    from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace

    data, method = settings.data, meta["name"]
    if meta["sampling"] not in SAMPLINGS:
        raise ValueError(f"{method}: unhandled sampling {meta['sampling']!r}; add its mask rules.")
    out: list[tuple[str, str]] = []
    rank, unit = (3, "volumes") if solves_volume(meta) else (2, "slices")
    if resolve_model_spatial_dims(settings.model) != rank:
        message = f"{method} solves {unit}: set model.spatial_dims: {rank}."
        out.append(("model.spatial_dims", message))
    channels = expected_out_channels(meta, settings.model.in_channels)
    on_items = data.dataset_type == ITEMS_ROUTE
    if on_items:
        out = []  # an item names its own axes, and its outputs are scored by name
    elif channels is None:
        kwargs = settings.model.model_kwargs or {}
        given, drift = kwargs.get("solver_params") or {}, kwargs.get("drift_order")
        out += fit_phase_defects(settings, meta) + fit_scoring_defects(settings, meta)
        out += fit_data_defects(settings, meta, given, settings.model.in_channels, drift=drift)
    elif settings.model.out_channels != channels:
        out.append(
            (
                "model.out_channels",
                f"{method} returns {meta['output_domain']}: set model.out_channels: {channels}.",
            )
        )
    out += regime_defects(settings, meta, method)
    if on_items:
        return out + item_route_defects(settings, meta)
    if (samples := samples_defects(settings, meta)) is not None:
        return out + samples
    if data.dataset_type == KSPACE_SERIES:
        return out + series_defects(settings, meta)
    out += array_defects(data, meta)
    if not serves_images(meta, data) and not loader_serves_kspace(settings):
        said = f"{method} reads k-space and this loader serves images."
        if meta["input_domain"] == "coil_images":
            said = f"{method} reads complex images: set data.quantitative.input_holds: complex."
        out.append(("data.dataset_type", said))
    twin = twin_series_defects(settings, meta)
    out += axis_defects(data, meta) + map_defects(data, meta) if twin is None else twin
    fitted = returns_maps(meta)
    if reason := unscored_outputs(meta):
        out.append(("model.model_kwargs.method", reason))
    elif fitted:
        out += target_map_defects(data, meta)
    if solves_volume(meta):
        out += volume_defects(settings, meta)
    elif twin is None and "mask" in meta["required"] and not mask_is_region(meta):
        # An object mask on this route is the constructor's refusal, not a masking transform's.
        params = (settings.model.model_kwargs or {}).get("solver_params") or {}
        out += sampling_defects(settings, meta, params, settings.model.in_channels // 2)
    out += scale_defects(settings, meta)
    scoring = None if settings.validation is None else settings.validation.scoring
    allowed = _SCORE_COILS if meta["output_domain"] in COIL_RESOLVED else _SCORE_IMAGE
    if (
        not fitted
        and loader_serves_kspace(settings)
        and scoring is not None
        and scoring.output_transform not in allowed
    ):
        out.append(
            (
                "validation.scoring.output_transform",
                f"{method} returns {meta['output_domain']} and the target is k-space: set "
                f"validation.scoring.output_transform to one of {list(allowed)}.",
            )
        )
    return out


@register_witness(
    _NAME,
    category="model",
    stage=Stage.DECLARE,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="A classical_recon arm meets its solver's requirements",
    fix_hint="Each message names the key to change.",
)
def classical_recon_requirements_met(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the arm cannot hand its solver what the solver's row requires."""
    settings = subject.settings
    message, keys = "not a classical_recon arm", ()
    defects: list[tuple[str, str]] = []
    if settings.model.model_type == "classical_recon":
        from spectramr.models.generators.classical_recon import solver_meta

        try:
            meta = solver_meta((settings.model.model_kwargs or {}).get("method"))
        except (ImportError, ValueError) as exc:
            defects = [("model.model_kwargs.method", str(exc))]
        else:
            defects = classical_recon_defects(settings, meta)
            message = f"{meta['name']}: every requirement is declared"
    elif (unread := settings.data.quantitative.input_maps) and not declares_seats(settings):
        said = f"{settings.model.model_type} reads no input map, and {unread} are declared."
        defects = [("data.quantitative.input_maps", said)]
    if defects:
        keys = tuple(k for k, _ in defects)
        message = " | ".join(m for _, m in defects)
    return WitnessVerdict(
        witness_name=_NAME,
        passed=not defects,
        message=message,
        severity=Severity.ERROR if defects else Severity.INFO,
        category="model",
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=keys,
    )


__all__ = ["classical_recon_defects", "classical_recon_requirements_met"]

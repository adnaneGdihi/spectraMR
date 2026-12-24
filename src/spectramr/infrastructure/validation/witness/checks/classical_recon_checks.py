"""Witness: a ``classical_recon`` arm gives its ``spectramr_io`` method what the method needs.

The method and its parameters are refused by the model's ``model_kwarg_refusals``; these are
the requirements only the whole config can answer.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.loader_mask_rules import loader_draws_line_mask
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.infrastructure.builders.directors.infer_split import masking_transforms
from spectramr.infrastructure.validation.witness.checks.classical_recon_fits import (
    fit_call_defects,
    fit_record_defects,
    fit_scoring_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_masks import (
    SAMPLINGS,
    drawn_masks,
    mask_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_noncartesian import (
    samples_defects,
)
from spectramr.infrastructure.validation.witness.checks.classical_recon_series import (
    series_defects,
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
from spectramr.models.generators.classical_recon_arrays import (
    ARRAY_OWNERS,
    DELIVERED_AXES,
    KSPACE_SERIES,
)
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
    from spectramr.models.generators.classical_recon import required_arrays

    data, method = settings.data, meta["name"]
    if meta["sampling"] not in SAMPLINGS:
        raise ValueError(f"{method}: unhandled sampling {meta['sampling']!r}; add its mask rules.")
    out: list[tuple[str, str]] = []
    rank, unit = (3, "volumes") if solves_volume(meta) else (2, "slices")
    if resolve_model_spatial_dims(settings.model) != rank:
        message = f"{method} solves {unit}: set model.spatial_dims: {rank}."
        out.append(("model.spatial_dims", message))
    channels = expected_out_channels(meta, settings.model.in_channels)
    if channels is None:
        out += fit_scoring_defects(settings, meta) + fit_call_defects(settings, meta)
        out += fit_record_defects(settings)
    elif settings.model.out_channels != channels:
        out.append(
            (
                "model.out_channels",
                f"{method} returns {meta['output_domain']}: set model.out_channels: {channels}.",
            )
        )
    workflow = settings.workflow
    regime = None if workflow is None else workflow.regime
    if regime is not None and regime.value not in meta["workflows"]:
        out.append(
            (
                "workflow.regime",
                f"{method} does not serve workflow.regime {regime.value!r}; it serves "
                f"{meta['workflows']}. Choose such a method or correct the regime.",
            )
        )
    if (samples := samples_defects(settings, meta)) is not None:
        return out + samples
    if data.dataset_type == KSPACE_SERIES:
        return out + series_defects(settings, meta)
    for array in required_arrays(meta):
        owner = ARRAY_OWNERS.get(array)
        if owner is not None and not owner.declared(data):
            out.append((owner.key, f"{method} requires {array!r}: set {owner.key}."))
    if meta["input_domain"] != "image" and not loader_serves_kspace(settings):
        out.append(("data.dataset_type", f"{method} reads k-space and this loader serves images."))
    for axis in meta["coupled"]:
        route = DELIVERED_AXES.get(axis)
        if route is None or route.domain != meta["input_domain"]:
            out.append(
                (
                    "data.dataset_type",
                    f"{method} solves {axis!r} together and no loader delivers that axis to a "
                    f"{meta['input_domain']} method.",
                )
            )
        elif not route.declared(data):
            out.append(("data.dataset_type", f"{method} requires {axis!r}: set {route.key}."))
    transforms = [t.name for t in (data.processing.transforms or [])]
    if (
        "maps" in meta["required"]
        and data.coil_maps_root is None
        and "espirit_sensitivity" not in transforms
    ):
        out.append(
            (
                "data.coil_maps_root",
                f"{method} requires coil maps: declare data.coil_maps_root or the "
                "`espirit_sensitivity` transform.",
            )
        )
    outputs = [o[0] for o in meta["outputs"]]
    quantitative = data.quantitative
    fitted = returns_maps(meta)
    if reason := unscored_outputs(meta):
        out.append(("model.model_kwargs.method", reason))
    elif fitted and not (quantitative.enabled and quantitative.target_maps):
        out.append(
            (
                "data.quantitative.target_maps",
                f"{method} returns the maps {outputs}: set data.quantitative.enabled and name "
                "the ones to score in data.quantitative.target_maps.",
            )
        )
    elif fitted and (missing := sorted(set(quantitative.target_maps) - set(outputs))):
        out.append(
            (
                "data.quantitative.target_maps",
                f"{method} returns {outputs}, not the target map(s) {missing}.",
            )
        )
    loader_draws = loader_draws_line_mask(settings)
    masked = masking_transforms(settings) or loader_draws
    if solves_volume(meta):
        out += volume_defects(settings, meta)
    elif "mask" in meta["required"] and not mask_is_region(meta):
        # An object mask on this route is the constructor's refusal, not a masking transform's.
        masks, refused = drawn_masks(settings, loader_draws)
        out += refused + mask_defects(masks, meta, settings.model.in_channels // 2)
        if not masked:
            out.append(
                (
                    "data.processing.transforms",
                    f"{method} requires the sampling mask and nothing here undersamples: add a "
                    "masking transform, or data.trajectory: cartesian with "
                    "undersampling.base_acceleration above 1.",
                )
            )
    if NormalizationPlan.from_config(settings).kspace.log_compressed:
        out.append(
            (
                "data.processing.enable_log_scaling",
                f"{method} solves in linear k-space: set "
                "data.processing.enable_log_scaling: false.",
            )
        )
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
    elif unread := settings.data.quantitative.input_maps:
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

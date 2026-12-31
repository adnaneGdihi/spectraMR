"""How the maps of a fit on the ``quantitative`` loader may be scored, and what its images must hold.
``fit_call`` tries the arm's own solve."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.models.generators.classical_recon_arrays import (
    SERIES_MAPS,
    map_channels,
    mixed_units,
)
from spectramr.models.generators.classical_recon_item_checks import magnitude_refusal
from spectramr.models.generators.classical_recon_volumes import solves_volume

__all__ = [
    "fit_phase_defects",
    "fit_scoring_defects",
    "holds_complex",
    "input_refusal",
    "target_map_defects",
]


def fit_scoring_defects(settings: Any, meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What a fit's maps cannot be scored with: a wrong channel count, mixed units, a transform,
    or a metric or loss that reads the neighbours of a failed voxel."""
    # Local: the training package is heavier than the audit's import should be.
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        scoring_compute_names,
    )
    from spectramr.infrastructure.training.utils.support_metrics import (
        POINTWISE_LOSSES,
        POINTWISE_METRICS,
    )

    method, out = meta["name"], []
    image_type = NormalizationPlan.from_config(settings).image_type
    if image_type != "none":
        out.append(
            (
                "data.processing.normalization_type",
                f"{method} reads signal intensities and is scored in physical units: the images "
                f"are normalized ({image_type!r}). Set normalization_type: none and turn off "
                "enable_image_normalization and enable_image_rescale.",
            )
        )
    maps = list(settings.data.quantitative.target_maps)
    width = _map_channels(settings, maps)
    if maps and settings.model.out_channels != width:
        out.append(
            (
                "model.out_channels",
                f"{method} is scored on {width} map(s): set model.out_channels: {width}.",
            )
        )
    if reason := mixed_units(meta, maps):
        out.append(("data.quantitative.target_maps", reason))
    scoring = None if settings.validation is None else settings.validation.scoring
    if scoring is not None and scoring.output_transform not in (None, "none"):
        out.append(
            (
                "validation.scoring.output_transform",
                f"{method} returns maps in physical units: remove the transform "
                f"{scoring.output_transform!r}.",
            )
        )
    key, metrics = (
        "validation.scoring.compute",
        scoring_compute_names(getattr(scoring, "compute", None)),
    )
    if metrics is None:  # The metrics block decides, as in ``validation_metric_set``.
        key = "metrics.compute"
        # The method reads no attribute of its mixin, which only a strategy is built from.
        unbound: Any = SimpleNamespace()
        metrics = MetricsMixin._extract_metrics_from_config(unbound, settings.metrics)
    for domain in ("kspace_losses", "complex_losses", "latent_losses"):
        if names := [entry.name for entry in getattr(settings.losses, domain)]:
            out.append(
                (
                    f"losses.{domain}",
                    f"{method} returns real maps, not k-space, complex images or a latent: declare "
                    f"{names} under losses.image_losses or remove them.",
                )
            )
    declared = (
        (key, metrics, POINTWISE_METRICS),
        (
            "losses.image_losses",
            [entry.name for entry in settings.losses.image_losses],
            POINTWISE_LOSSES,
        ),
    )
    for key, names, allowed in declared:
        if spatial := sorted({str(n) for n in names} - allowed):
            out.append(
                (
                    key,
                    f"{method} leaves failed voxels out of its maps and {spatial} read their "
                    f"neighbours: choose from {sorted(allowed)}.",
                )
            )
    return out


def _map_channels(settings: Any, maps: list[str]) -> int:
    """The channels of the arm's own images' maps. A network behind an ``input_fit`` takes and
    returns the same number; ``fit_call`` compares it with the records."""
    images = settings.model.in_channels
    if SERIES_MAPS & set(maps) and settings.model.model_type != "classical_recon":
        return images
    return map_channels(maps, images // (2 if holds_complex(settings.data) else 1))


def holds_complex(data: Any) -> bool:
    """Each image is two channels."""
    return data.quantitative.input_holds == "complex"


def input_refusal(data: Any, meta: Mapping[str, Any], params: Mapping[str, Any]) -> str | None:
    """Why the images of the quantitative loader lack a sign or phase the method reads."""
    return magnitude_refusal(meta, params, data.quantitative.input_holds)


def fit_phase_defects(settings: Any, meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Magnitude images for a ``classical_recon`` fit that reads their sign or phase."""
    out: list[tuple[str, str]] = []
    kwargs = settings.model.model_kwargs or {}
    # A volume method's field maps keep their sign; the images of a series are magnitudes.
    if settings.data.dataset_type == "quantitative" and not solves_volume(meta):
        params = kwargs.get("solver_params") or {}
        # A signal that is never negative is known with its sign.
        stated = kwargs.get("nonnegative_signal") and not magnitude_refusal(meta, params, "signed")
        if not stated and (reason := input_refusal(settings.data, meta, params)):
            out.append(
                (
                    "model.model_kwargs.nonnegative_signal",
                    f"{reason} If the signal itself is never negative in this arm's data, state "
                    "model.model_kwargs.nonnegative_signal: true; if the files hold the sign or the "
                    "phase, state data.quantitative.input_holds; else serve such images by "
                    "data.dataset_type: solver_items.",
                )
            )
    return out


def target_map_defects(data: Any, meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The maps to score, which are outputs of the fit."""
    outputs, block = [o[0] for o in meta["outputs"]], data.quantitative
    key, method = "data.quantitative.target_maps", meta["name"]
    if not (block.enabled and block.target_maps):
        said = (
            f"{method} returns the maps {outputs}: set data.quantitative.enabled and name "
            "the ones to score in data.quantitative.target_maps."
        )
        return [(key, said)]
    if missing := sorted(set(block.target_maps) - set(outputs)):
        return [(key, f"{method} returns {outputs}, not the target map(s) {missing}.")]
    return []

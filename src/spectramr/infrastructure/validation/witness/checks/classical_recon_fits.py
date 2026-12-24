"""Rules of ``classical_recon.requirements_met`` for a fit: how its maps may be scored, and that the
library accepts the arm's own scan parameters."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.index.quantitative_index import load_quantitative_manifest
from spectramr.data.index.scan_records import check_scan_values
from spectramr.models.generators.classical_recon_arrays import (
    ARRAY_OWNERS,
    DELIVERED_AXES,
    arrays_to_collect,
    mixed_units,
)
from spectramr.models.generators.classical_recon_outputs import required_arrays
from spectramr.models.generators.classical_recon_scan import scan_values, with_scan_parameters

__all__ = ["fit_call_defects", "fit_record_defects", "fit_scoring_defects"]


def fit_call_defects(settings: Any, meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What the library refuses of the arm's own call: the number of images, the scan parameters
    beside them (one per image, distinct, in range) and the input maps the method does not read.

    One solve of a few constant voxels, so its rules are asked for and not copied. An arm whose
    arrays only the records know (b-values) is not tried.
    """
    from spectramr_io import solvers

    method, data = meta["name"], settings.data
    unread = [str(n) for n in data.quantitative.input_maps if n not in meta["arrays"]]
    if unread:
        return [
            (
                "data.quantitative.input_maps",
                f"{method} does not read the input map(s) {unread}; it reads "
                f"{sorted(meta['arrays'])}.",
            )
        ]
    owners = {n: ARRAY_OWNERS.get(n) for n in arrays_to_collect(required_arrays(meta), data)}
    if (
        not meta["voxelwise"]
        or meta["input_domain"] != "image"
        or not set(meta["coupled"]) <= set(DELIVERED_AXES)
        or not all(o and o.trial and o.declared(data) for o in owners.values())
    ):
        return []
    # A voxelwise method does not depend on the size of the plane.
    images = torch.ones(1, settings.model.in_channels, 4, 4, dtype=torch.complex64)
    params = (settings.model.model_kwargs or {}).get("solver_params") or {}
    try:
        arrays = {name: owner.trial(data) for name, owner in owners.items()}
        params = with_scan_parameters(meta, params, scan_values(data))
        solvers.solve(method, images, arrays=arrays, **params)
    except (TypeError, ValueError) as exc:
        keys = [owner.key for owner in owners.values()]
        where = " / ".join(["model.in_channels", "model.model_kwargs.solver_params", *keys])
        return [(where, f"{exc} Check {where}.")]
    return []


def fit_record_defects(settings: Any) -> list[tuple[str, str]]:
    """Scan values the manifest's records state otherwise than the config. The data build raises on
    the same; the audit builds no index, and a manifest that is not on this machine is not judged.
    """
    data = settings.data
    path = getattr(getattr(data, "source", None), "index_path", None)
    if data.dataset_type != "quantitative" or not path or not Path(path).is_file():
        return []
    try:
        records = load_quantitative_manifest(path, list(data.quantitative.target_maps))
        check_scan_values(data.acquisition_metadata, records)
    except (KeyError, ValueError) as exc:
        return [("data.acquisition_metadata.defaults", str(exc))]
    return []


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
    if maps and settings.model.out_channels != len(maps):
        out.append(
            (
                "model.out_channels",
                f"{method} is scored on {len(maps)} map(s): set model.out_channels: {len(maps)}.",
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
        metrics = MetricsMixin._extract_metrics_from_config(SimpleNamespace(), settings.metrics)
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

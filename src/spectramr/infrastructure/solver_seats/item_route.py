"""What an arm on ``data.dataset_type: solver_items`` must declare.

Each item states its arrays, units, axes and what its numbers hold; ``classical_recon_item_checks``
compares that with the solver's row. The rules about masks, map stores and metric transforms do not
apply.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.index.manifest_v1 import ManifestAbsentError
from spectramr.data.index.solver_items_index import ROUTE
from spectramr.data.plane_spec.solver_items_options import solver_items_defects
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.classical_recon_item_checks import check_manifest, item_parameters
from spectramr.models.generators.classical_recon_outputs import returns_maps

__all__ = ["item_arm_defects", "item_route_defects", "simulated_defects"]


def _record_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]]:
    """What the records themselves lack; a manifest that is not on this machine is not judged."""
    data, key = settings.data, "data.source.index_path"
    try:
        kwargs = settings.model.model_kwargs or {}
        given = kwargs.get("solver_params") or {}
        params = item_parameters(meta, given)
        check = check_manifest(meta, params, given, data, kwargs.get("drift_order"))
    except ManifestAbsentError:
        return []
    except ValueError as exc:
        return [(key, str(exc))]
    out = [(key, defect) for defect in check.defects]
    return out + simulated_defects(settings, check.simulated)


def simulated_defects(settings: Any, simulated: int) -> list[tuple[str, str]]:
    """An arm on ``simulated`` simulated items whose name or description does not say so."""
    out, metadata = [], settings.metadata
    for field in ("name", "description"):
        if simulated and "simulated" not in str(getattr(metadata, field, "") or "").lower():
            out.append(
                (
                    f"metadata.{field}",
                    f"{simulated} item(s) are simulated: say SIMULATED in metadata.{field}.",
                )
            )
    return out


def item_route_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]]:
    """The defects of a ``classical_recon`` arm whose ``data.dataset_type`` is ``solver_items``."""
    out = item_arm_defects(settings, meta["name"], fitted=returns_maps(meta))
    # The strategy serves both tasks, so the solver's row is what the declared one is held to.
    task = None if settings.workflow is None else settings.workflow.task
    if task is not None and task.value != meta["task"]:
        said = f"{meta['name']} is a {meta['task']} method, not {task.value!r}."
        out.append(("workflow.task", said))
    if settings.data.source.index_path and settings.data.solver_items.score:
        out += _record_defects(settings, meta)
    return out


def item_arm_defects(settings: Any, name: str, *, fitted: bool) -> list[tuple[str, str]]:
    """What the arm declares against the route itself; ``fitted`` when ``name`` returns maps."""
    # Local: the builder imports this package, and the training package imports the builder.
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        scoring_compute_names,
    )
    from spectramr.infrastructure.training.strategies.solver_items_strategy import (
        SolverItemsStrategy,
    )
    from spectramr.infrastructure.training.utils.support_metrics import POINTWISE_METRICS
    from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating

    out = solver_items_defects(settings.data)
    strategy, refusal = strategy_class_tolerating(settings, tolerate=(ConfigurationError,))
    if strategy is None or not issubclass(strategy, SolverItemsStrategy):
        resolved = refusal if strategy is None else strategy.__name__
        out.append(
            (
                "training.strategy_class",
                f"{name} on {ROUTE} is run and scored by SolverItemsStrategy; this arm resolves "
                f"{resolved}.",
            )
        )
    validation = settings.validation
    scoring = None if validation is None else validation.scoring
    if validation is not None:
        if (size := validation.loader.batch_size) != 1:
            key = "validation.loader.batch_size"
            out.append((key, f"{ROUTE} solves one item per batch: set {key}: 1, not {size}."))
        if validation.per_batch_rows:
            key = "validation.per_batch_rows"
            out.append(
                (key, f"{ROUTE} items name their own axes and are not cut: set {key}: false.")
            )
    if scoring is not None and scoring.output_transform not in (None, "none"):
        key = "validation.scoring.output_transform"
        out.append((key, f"{ROUTE} scores the outputs as they are: remove the transform."))
    names = scoring_compute_names(getattr(scoring, "compute", None)) or []
    if fitted and (spatial := sorted({str(n) for n in names} - POINTWISE_METRICS)):
        out.append(
            (
                "validation.scoring.compute",
                f"{name} leaves failed voxels out of its maps and {spatial} read their neighbours: "
                f"choose from {sorted(POINTWISE_METRICS)}.",
            )
        )
    return out

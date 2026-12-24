"""Helpers for ``spectramr meta-evaluate``: yardstick and severity parsing, the full harness, the Blackwell block."""

import argparse
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _damage_yardsticks_arg(value: str) -> tuple[str, ...]:
    """argparse ``type=`` over core's ``parse_yardsticks``; its message becomes the exit-2 error."""
    from spectramr.core.metrics.meta_evaluation.damage import parse_yardsticks

    try:
        return parse_yardsticks(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _severity_axes_setting(args: argparse.Namespace) -> dict[str, Any] | None:
    """``--severity-axes`` loaded once through the registry-checked loader, or ``None``."""
    path = getattr(args, "severity_axes", None)
    if path is None:
        return None
    from spectramr.infrastructure.physics.severity_local import load_severity_axes_file

    return dict(load_severity_axes_file(path))


def _meta_evaluate_full_harness(
    args: argparse.Namespace,
    clean_volumes: list,
    eval_mode: str,
    content_grid: dict[str, object] | None = None,
) -> int:
    """Run the full §8 NR-metric validation harness and emit per-metric cards.

    Driven by ``meta-evaluate --tiers ...``. Delegates to
    :class:`NRMetricValidationUseCase.run_validation` (the application-layer
    orchestrator) and writes the cards / ranking / redundancy / aggregator block
    to ``--out``. Research-mode: this is HOW the NR battery is validated.
    """
    import json

    from spectramr.application.use_cases.nr_metric_validation_use_case import (
        DEFAULT_NR_BATTERY,
        HARNESS_TIERS,
        NRMetricValidationConfig,
        NRMetricValidationUseCase,
    )

    raw_tiers = list(args.tiers) if args.tiers else list(HARNESS_TIERS)
    if any(t == "all" for t in raw_tiers):
        tiers = tuple(HARNESS_TIERS)
    else:
        unknown = [t for t in raw_tiers if t not in HARNESS_TIERS]
        if unknown:
            logger.error(
                "unknown --tiers value(s) %s; valid: %s (or 'all')",
                unknown,
                list(HARNESS_TIERS),
            )
            return 1
        tiers = tuple(raw_tiers)

    metrics = tuple(args.metrics) if args.metrics else DEFAULT_NR_BATTERY
    config = NRMetricValidationConfig(
        severity_axes=_severity_axes_setting(args),
        damage_yardsticks=tuple(getattr(args, "damage_yardsticks", ())),
        metrics=metrics,
        n_severities_per_family=args.severities,
        seed=args.seed,
        eval_mode=eval_mode,
        tiers=tiers,
        register_aggregator=bool(getattr(args, "register_aggregator", False)),
    )
    logger.info(
        "NR validation harness: tiers=%s metrics=%d (RESEARCH-MODE, "
        "validation-pending — not for training)",
        list(tiers),
        len(metrics),
    )
    result = NRMetricValidationUseCase(config).run_validation(clean_volumes)
    if content_grid and isinstance(result, dict):
        result["content_grid"] = content_grid

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(result, f, indent=2, default=float)
    logger.info("Wrote NR validation cards to %s", args.out)

    # §8.8 reporting: cards CSV + markdown (+ figures) alongside the JSON.
    if getattr(args, "tables", False) or getattr(args, "figures", False):
        from spectramr.application.use_cases.nr_validation.report import (
            write_nr_validation_report,
        )

        report_dir = args.tables_dir or args.figures_dir or args.out.parent
        report_paths = write_nr_validation_report(
            result, report_dir, figures=bool(getattr(args, "figures", False))
        )
        logger.info("Wrote %d NR validation report file(s) to %s", len(report_paths), report_dir)
        for p in report_paths:
            logger.info("  - %s", p)

    # Compact console card summary: metric -> per-tier pass/fail + overall.
    card_summary = {
        m: {
            "overall_pass": card["overall_pass"],
            "tiers": {t: v["passed"] for t, v in card["tiers"].items()},
        }
        for m, card in result["cards"].items()
    }
    print(
        json.dumps(
            {
                "research_mode": True,
                "tiers_run": result["tiers_run"],
                "n_samples": result["n_samples"],
                "cards": card_summary,
                "redundancy_kept": (result["redundancy"] or {}).get("kept"),
                "aggregator_backend": (result["aggregator"] or {}).get("backend"),
            },
            indent=2,
            default=float,
        )
    )
    return 0


def _blackwell_catalogues() -> dict[str, tuple[Any, Any]]:
    """``--blackwell-catalogue`` name -> (ranker class, catalogue factory)."""
    from spectramr.core.metrics.meta_evaluation.blackwell.coil_catalogue import (
        coil_relation_catalogue,
    )
    from spectramr.core.metrics.meta_evaluation.rankers import (
        BlackwellConsistencyRanker,
        BlackwellRelationRanker,
        radial_catalogue,
    )
    from spectramr.infrastructure.physics.degradations.diagonal_catalogue import (
        registry_catalogue,
    )
    from spectramr.infrastructure.physics.degradations.garbling_catalogue import (
        garbling_catalogue,
    )
    from spectramr.infrastructure.physics.degradations.nuisance_catalogue import (
        nuisance_catalogue,
    )

    return {
        "radial": (BlackwellConsistencyRanker, radial_catalogue),
        "registry": (BlackwellConsistencyRanker, registry_catalogue),
        "multicoil": (BlackwellRelationRanker, coil_relation_catalogue),
        "nuisance": (BlackwellRelationRanker, nuisance_catalogue),
        "garbling": (BlackwellRelationRanker, garbling_catalogue),
    }


def _blackwell_block(config: Any, catalogue: str, metric_set: Any, dataset: Any) -> dict[str, Any]:
    """The opt-in Blackwell ranker's summary block; a tie is recorded, not raised."""
    from spectramr.core.metrics.meta_evaluation.ranking_guards import (
        DegenerateRankingError,
        assert_not_degenerate,
    )

    ranker_cls, factory = _blackwell_catalogues()[catalogue]
    bw = ranker_cls(config, catalogue_factory=factory).report(metric_set, dataset)
    degenerate = None
    try:
        assert_not_degenerate(list(bw.scores.values()), name=bw.method)
    except DegenerateRankingError as exc:
        degenerate = str(exc)
        logger.warning("blackwell: %s", degenerate)
    logger.info("blackwell ranks: %s", None if degenerate else bw.ranks)
    return {
        "config": config.provenance(),
        "scores": bw.scores,
        "ranks": None if degenerate else bw.ranks,
        "degenerate": degenerate,
        "diagnostics": bw.diagnostics,
    }


def _content_failure_exit(content_grid: dict[str, object], out: Path) -> int:
    """Exit 1 when a content was skipped or graded on synthetic assets; the summary is kept."""
    load = content_grid.get("load_failures") or {}
    assets = content_grid.get("asset_failures") or {}
    if not load and not assets:
        return 0
    logger.error(
        "meta-evaluate wrote %s but %d content(s) failed pseudo-GT %s and %d fell back to "
        "synthetic coil assets %s; the ranking does not cover the requested set.",
        out,
        len(load),
        sorted(load),
        len(assets),
        sorted(assets),
    )
    return 1

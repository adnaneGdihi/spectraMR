"""``spectramr meta-evaluate``."""

import argparse
import logging
from typing import Any

from spectramr.cli.commands._shared import _resolve_device
from spectramr.cli.commands.meta_evaluate_inputs import (
    _load_clean_volumes,
    _synthesize_phantom_volumes,
)
from spectramr.cli.commands.meta_evaluate_support import (
    _blackwell_block,
    _blackwell_catalogues,
    _content_failure_exit,
    _meta_evaluate_full_harness,
    _severity_axes_setting,
)

logger = logging.getLogger(__name__)


def meta_evaluate(args: argparse.Namespace) -> int:
    """Run the five-method meta-evaluation against a chosen metric set."""
    import json

    from spectramr.core.metrics import list_available
    from spectramr.core.metrics.meta_evaluation import (
        MetaEvaluationPipeline,
        MetricSet,
        SimulatorConfig,
        resolve_eval_mode,
    )

    # Validate the evaluation dimensionality FIRST — '3d' must fail loud before
    # we spend any time loading volumes / estimating coil maps (pitfall #15).
    eval_mode = resolve_eval_mode(getattr(args, "eval_mode", "2d"))

    device = _resolve_device(getattr(args, "device", "auto"))
    logger.info("meta-evaluate runtime device: %s", device)

    # Strict loader contract:
    #   --input omitted          → deterministic synthetic phantoms (smoke).
    #   --input set & missing    → FileNotFoundError (don't mask the typo).
    #   --input set & empty      → RuntimeError       (don't mask missing data).
    # See CLAUDE.md pitfalls #9 (no silent fallbacks) and #10 (warnings ≠ ok).
    # Real acquisition assets, keyed by content_id, populated from multi-coil
    # .h5 inputs so the NR/physics battery is graded on the true measurement.
    real_assets: dict[str, object] = {}
    content_grid: dict[str, object] = {}
    if args.input is not None:
        contrasts = tuple(args.contrasts) if args.contrasts else None
        clean_volumes = _load_clean_volumes(
            args.input,
            max_subjects=args.max_subjects,
            max_contrasts=args.max_contrasts,
            contrasts=contrasts,
            device=device,
            assets_out=real_assets,
            dataset_kind=args.dataset_kind,
            allow_incomplete=args.allow_incomplete_subjects,
            grid_out=content_grid,
        )
        logger.info(
            "Loaded %d clean reference volume(s) from %s (max_subjects=%d, max_contrasts=%d)",
            len(clean_volumes),
            args.input,
            args.max_subjects,
            args.max_contrasts,
        )
    else:
        logger.info(
            "--input omitted; synthesizing %d phantom slices (smoke mode).",
            args.synthetic_n,
        )
        clean_volumes = _synthesize_phantom_volumes(args.synthetic_n, args.seed)
        if device.type != "cpu":
            clean_volumes = [(tag, t.to(device)) for tag, t in clean_volumes]

    # ``--tiers`` routes to the FULL §8 validation harness (per-metric cards
    # across the label-free tiers + aggregator), not the bare ranking. It implies
    # NR-battery semantics and reuses the same loaded clean references.
    tiers_arg = getattr(args, "tiers", None)
    if tiers_arg is not None:
        return _meta_evaluate_full_harness(
            args, clean_volumes, eval_mode, content_grid=content_grid
        )

    # Resolve the metric set. ``--nr-battery`` defaults to the label-free
    # no-reference battery and drives the sweep with the audited digital-twin
    # degradations (spec §8.1); otherwise a curated short list.
    nr_battery = bool(getattr(args, "nr_battery", False))
    if args.metrics:
        requested = args.metrics
    elif nr_battery:
        from spectramr.application.use_cases.nr_metric_validation_use_case import (
            DEFAULT_NR_BATTERY,
        )

        requested = list(DEFAULT_NR_BATTERY)
    else:
        requested = ["psnr", "ssim", "rmse", "mae"]
    available = set(list_available())
    unknown = [n for n in requested if n not in available]
    if unknown:
        # No-silent-fallback (CLAUDE.md #9; mirrors the --tiers handling above):
        # a typo'd --metrics name must abort, not silently yield a smaller
        # ranking that looks like a successful run.
        raise ValueError(
            f"--metrics contains unregistered metric(s): {sorted(unknown)}; "
            f"available: {sorted(available)}"
        )
    valid = list(requested)

    # Wrap every metric with the safe-call adapter so registry-quirks
    # (4-D-only conv2d, multi-return tuples, dependency-missing crashes)
    # don't take down the run. Crashing metrics show up as NaN rows in
    # the CSVs / figures rather than aborting the pipeline.
    from spectramr.core.metrics.meta_evaluation.metric_adapter import (
        build_safe_metric_set,
    )

    metric_set = MetricSet(**build_safe_metric_set(valid))

    pipeline = MetaEvaluationPipeline.from_defaults()
    # Degradation SSOT (critique C2): production meta-evaluation injects the audited
    # digital-twin degradation registry (the physics SSOT) as the simulator operator
    # library via the dependency-inversion seam, so EVERY run — bare or --nr-battery —
    # is scored against the SAME physically-faithful, (theta, seed)-deterministic
    # corruptions. The dependency-free core ``DEGRADATION_LIBRARY`` (8 simpler ops) is
    # only used when ``--core-degradations`` is set (e.g. a physics-less environment),
    # never silently mixed with the physics ops. The resolved library is stamped into
    # the run summary (``degradation_provenance``).
    use_core = bool(getattr(args, "core_degradations", False))
    sim_families = None
    operator_library = None
    severity_axes = _severity_axes_setting(args)
    damage_yardsticks = tuple(getattr(args, "damage_yardsticks", ()))
    sim_extras: dict[str, Any] = {"damage_yardsticks": damage_yardsticks}
    if use_core and severity_axes:
        raise ValueError(
            "--severity-axes needs the digital-twin degradations; drop --core-degradations"
        )
    if not use_core:
        from spectramr.application.use_cases.nr_metric_validation_use_case import (  # noqa: I001
            DEFAULT_FAMILIES,
            simulator_extras,
            build_physics_operator_library,
        )

        sim_families = list(DEFAULT_FAMILIES)
        operator_library = build_physics_operator_library(sim_families, severity_axes)
        sim_extras = simulator_extras(operator_library, severity_axes, damage_yardsticks)
        logger.info("degradation SSOT: digital-twin families = %s", sim_families)
    else:
        logger.info("degradation SSOT: dependency-free core library (--core-degradations)")
    pipeline.simulator_config = SimulatorConfig(
        families=sim_families,
        n_severities_per_family=args.severities,
        seed=args.seed,
        operator_library=operator_library,
        **sim_extras,
    )
    # Wire the run-shape knobs (each read → validated → stamped, pitfall #15).
    pipeline.eval_mode = eval_mode
    pipeline.use_betting = bool(getattr(args, "betting", False))
    pipeline.betting_alpha = float(getattr(args, "betting_alpha", 0.05))
    if not 0.0 < pipeline.betting_alpha < 1.0:
        raise ValueError(f"--betting-alpha must be in (0, 1), got {pipeline.betting_alpha}")
    # Cross-axis aggregator: "z" (Pareto-only z-weighted, default) or "kemeny"
    # (Condorcet-consistent L3⁺). Validated against the set the pipeline accepts so
    # a typo fails loud here, not deep in run() (pitfall #9).
    aggregator = str(getattr(args, "aggregator", "z"))
    if aggregator not in ("z", "kemeny"):
        raise ValueError(f"--aggregator must be 'z' or 'kemeny', got {aggregator!r}")
    pipeline.aggregator = aggregator
    # Pool hygiene: screen clones / broken metrics out of the voting pool.
    pipeline.screen_pool_enabled = bool(getattr(args, "screen_pool", False))
    # The opt-in Blackwell ranker runs beside the pool, never inside its aggregate. Its
    # config is built here so an invalid value fails before the sweep.
    blackwell_config = None
    blackwell_catalogue = "radial"
    if getattr(args, "blackwell", False):
        from spectramr.core.metrics.meta_evaluation.rankers import BlackwellConfig

        blackwell_config = BlackwellConfig(
            n_draws=int(args.blackwell_draws),
            q_fdr=float(args.blackwell_q_fdr),
            max_groups=int(getattr(args, "blackwell_max_groups", 2048)),
            seed=args.seed,
            envelope=str(getattr(args, "blackwell_envelope", "gaussian_blur")),
            max_contents=int(getattr(args, "blackwell_max_contents", 16)),
        )
        blackwell_catalogue = str(getattr(args, "blackwell_catalogue", "radial"))
        if blackwell_catalogue not in _blackwell_catalogues():
            raise ValueError(
                f"--blackwell-catalogue must be one of {sorted(_blackwell_catalogues())}, "
                f"got {blackwell_catalogue!r}"
            )
        # Mixed sizes are cropped and volumes sliced inside the ranker; two slices is
        # the floor for any per-content statistic.
        n_planes = sum(vol.numel() // (vol.shape[-2] * vol.shape[-1]) for _, vol in clean_volumes)
        if n_planes < 2:
            raise ValueError(f"--blackwell needs at least two 2-D slices; got {n_planes}")
    logger.info(
        "meta-evaluate run shape: eval_mode=%s aggregator=%s screen_pool=%s betting=%s%s",
        pipeline.eval_mode,
        pipeline.aggregator,
        pipeline.screen_pool_enabled,
        pipeline.use_betting,
        f" (alpha={pipeline.betting_alpha})" if pipeline.use_betting else "",
    )
    output = pipeline.run(metric_set, clean_volumes, assets_by_content=real_assets or None)

    summary = output.to_summary()
    summary["content_grid"] = content_grid or None
    summary["blackwell"] = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(summary, f, indent=2, default=float)
    if blackwell_config is not None:
        # The main summary is already on disk, so a failure here cannot lose it.
        summary["blackwell"] = _blackwell_block(
            blackwell_config, blackwell_catalogue, metric_set, output.dataset
        )
        with args.out.open("w") as f:
            json.dump(summary, f, indent=2, default=float)
    logger.info("Wrote meta-evaluation summary to %s", args.out)

    if getattr(args, "figures", False):
        from spectramr.core.metrics.meta_evaluation import render_figures

        fig_dir = args.figures_dir or args.out.parent / "figures"
        written = render_figures(output, fig_dir)
        logger.info("Rendered %d figure(s) to %s", len(written), fig_dir)
        for p in written:
            logger.info("  - %s", p)

    if getattr(args, "tables", False):
        from spectramr.core.metrics.meta_evaluation import write_tables

        tbl_dir = args.tables_dir or args.out.parent / "tables"
        written_tables = write_tables(output, tbl_dir)
        logger.info("Wrote %d CSV table(s) to %s", len(written_tables), tbl_dir)
        for p in written_tables:
            logger.info("  - %s", p)

    print(
        json.dumps(
            {
                "eval_mode": summary["eval_mode"],
                "betting": summary["betting"],
                "final_ranks": summary["final_ranks"],
                "final_scores": summary["final_scores"],
                "defensibility_flags": summary["defensibility_flags"],
            },
            indent=2,
            default=float,
        )
    )
    return _content_failure_exit(content_grid, args.out)

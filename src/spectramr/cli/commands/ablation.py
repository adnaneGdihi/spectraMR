"""``spectramr ablation``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _parse_vary_specs(vary: list[str] | None) -> dict[str, dict[str, object]]:
    """Turn ``--vary key=value`` strings into a ``run_ablation_study`` spec dict.

    Each ``--vary model.model_kwargs.force_pure_kspace=false`` becomes one named
    variant ``{"force_pure_kspace_false": {"overrides": {<path>: <parsed>}}}``.
    The value is parsed with the same type coercion as ``--override`` so
    ``false``/``1e-4``/``none`` land as bool/float/None, not strings.

    Raises:
        ValueError: on a malformed spec (no ``=``) — no silent fallback.
    """
    from spectramr.config.overrides import _parse_value  # canonical value parser (SSOT)

    specs: dict[str, dict[str, object]] = {}
    for raw in vary or []:
        if "=" not in raw:
            raise ValueError(f"--vary expects 'dotted.path=value', got {raw!r} (no '=').")
        path, value = raw.split("=", 1)
        path = path.strip()
        if not path:
            raise ValueError(f"--vary has an empty key in {raw!r}.")
        # Variant name: leaf key + value, sanitized — stable and human-readable.
        leaf = path.split(".")[-1]
        safe_val = str(value).strip().replace(".", "_").replace("/", "_")
        name = f"{leaf}_{safe_val}"
        specs[name] = {"overrides": {path: _parse_value(value)}}
    return specs


def ablation(args: argparse.Namespace) -> int:
    """Run an ablation study: baseline + one variant per ``--vary`` override.

    Trains the baseline config and each variant (a single dotted-path override),
    then writes ``ablation_results.json`` with the baseline→variant delta and
    %-change per validation metric.

    Example:
        spectramr ablation -c base.yaml \\
            --vary model.model_kwargs.force_pure_kspace=false \\
            --output-dir experiments/results/exp11_fpk_ablation --device cuda
    """
    from spectramr.pipelines.ablation import run_ablation_study, train_and_score

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        return 1

    try:
        ablations = _parse_vary_specs(args.vary)
    except ValueError as exc:
        logger.error(str(exc))
        return 2
    if not ablations:
        logger.error("ablation requires at least one --vary key=value spec.")
        return 2

    # Optional per-variant iteration cap for quick local sweeps: fold it into
    # every variant's override set so the baseline and variants are comparable.
    if getattr(args, "max_iterations", None):
        for spec in ablations.values():
            spec["overrides"]["training.max_iterations"] = int(args.max_iterations)

    output_dir = (
        Path(args.output_dir)
        if getattr(args, "output_dir", None)
        else config_path.parent / f"{config_path.stem}_ablation"
    )

    logger.info(
        f"[ablation] baseline={config_path.name}, "
        f"{len(ablations)} variant(s): {list(ablations)}, out={output_dir}"
    )
    if getattr(args, "max_iterations", None):
        logger.warning(
            "[ablation] baseline + %d variant(s) train SEQUENTIALLY in this "
            "process. For many arms / long runs use the cluster `campaign` "
            "command instead.",
            len(ablations),
        )

    results = run_ablation_study(
        config_path=config_path,
        ablations=ablations,
        output_dir=output_dir,
        evaluation_fn=train_and_score,
        # No ``or "cuda"``: an omitted --device must stay ``None`` so the
        # config's own device (and then the 9b resolver) decides. Pinning it
        # to "cuda" here made ``run.device`` unreachable for this verb AND
        # made the requirement unconditional, since resolve_compute_device
        # treats an explicit "cuda" as a hard requirement FORCE_CPU cannot
        # relax.
        device=getattr(args, "device", None),
    )

    # Surface the impact summary on the console.
    impact = results.get("impact_analysis", {})
    for name, metrics in impact.items():
        logger.info(f"[ablation] {name}:")
        for metric, d in metrics.items():
            logger.info(
                f"    {metric}: {d['baseline']:.6f} -> {d['variant']:.6f} ({d['pct_change']:+.2f}%)"
            )
    logger.info(f"[ablation] full results -> {output_dir / 'ablation_results.json'}")
    # A baseline or variant that failed is recorded in the JSON, but the exit code must say so too.
    from spectramr.pipelines.result_status import failure_reason

    failed = {"baseline": failure_reason(results.get("baseline_metrics"))}
    for name, arm in results.get("ablations", {}).items():
        failed[name] = failure_reason(arm.get("metrics"))
    failed = {name: reason for name, reason in failed.items() if reason is not None}
    for name, reason in failed.items():
        logger.error(f"[ablation] {name} failed: {reason}")
    return 1 if failed else 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Ablation command — baseline + one variant per --vary override, with an
    # automated baseline→variant delta report (ablation_results.json).
    ablation_parser = subparsers.add_parser(
        "ablation",
        help=(
            "Run an ablation study: train the baseline config plus one variant "
            "per --vary override, then report per-metric deltas. Sequential / "
            "local; use `campaign` for large cluster sweeps."
        ),
    )
    ablation_parser.add_argument(
        "--config", "-c", type=Path, required=True, help="Baseline config YAML"
    )
    ablation_parser.add_argument(
        "--vary",
        action="append",
        metavar="DOTTED.PATH=VALUE",
        help=(
            "Config override defining one variant (repeatable). Example: "
            "--vary model.model_kwargs.force_pure_kspace=false"
        ),
    )
    ablation_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write ablation_results.json (default: <config>_ablation/).",
    )
    ablation_parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Cap training iterations per arm (quick local sweeps).",
    )
    ablation_parser.add_argument("--device", "-d", default=None, help="Device (cuda/cpu/auto).")
    ablation_parser.set_defaults(func=ablation)

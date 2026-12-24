"""``spectramr report``."""

import argparse
from pathlib import Path

from spectramr.cli.commands._shared import _apply_log_level
from spectramr.cli.commands.report_views import (
    _report_compare,
    _report_contrasts,
    _report_dashboard,
)


def _recorded_seed(exp_dir: Path, config_settings) -> int | None:
    """The master seed a past run recorded: its ``resolved_config.json``, else the ``--config`` plan."""
    from spectramr.core.seeding import SeedPlan
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        RESOLVED_CONFIG_FILENAME,
        recorded_run_seed,
    )

    artifact = exp_dir / RESOLVED_CONFIG_FILENAME
    if artifact.is_file():
        recorded = recorded_run_seed(artifact)
        if recorded is not None:
            return recorded
    return None if config_settings is None else SeedPlan.from_settings(config_settings).master


def report(args: argparse.Namespace) -> int:
    """Generate canonical figures + tables for an experiment output dir.

    Runs the same orchestrator the end-of-training hook uses, so the output is
    identical whether training triggers it or you invoke it manually on a
    downloaded run. Pass ``--config`` to reuse that YAML's ``reporting:`` block
    (style / formats / dpi / figures / tables / QC / HTML) verbatim — full
    parity with the training hook. Explicit CLI flags override the config.
    """
    from spectramr.infrastructure.reporting import generate_report

    if not getattr(args, "dashboard", False) and (
        getattr(args, "sync_mlflow", False) or getattr(args, "tracking_uri", None)
    ):
        print("error: --sync-mlflow and --tracking-uri only apply with --dashboard")
        return 2
    if getattr(args, "tracking_uri", None) and not args.sync_mlflow:
        print("error: --tracking-uri is read only with --sync-mlflow")
        return 2
    if getattr(args, "dashboard", False):
        return _report_dashboard(args)
    if getattr(args, "contrasts", None) is not None or getattr(args, "contrast_pairs", None):
        return _report_contrasts(args)
    if args.exp_dir is None:
        print("error: --exp-dir is required (it is optional only with --contrasts)")
        return 2
    exp_dir: Path = args.exp_dir
    if getattr(args, "catalog", False):
        from spectramr.infrastructure.reporting.catalog import render_catalog

        res = render_catalog(exp_dir, style=args.style or "nature")
        n_ok = sum(1 for v in res["figures"].values() if v is not None)
        print(
            f"Catalog: {n_ok}/{len(res['figures'])} figures from built-in examples -> {res['html']}"
        )
        for fid, why in sorted(res["reasons"].items()):
            print(f"  {fid}: {why}")
        return 0 if n_ok == len(res["figures"]) else 1
    if not exp_dir.exists():
        print(f"error: experiment dir does not exist: {exp_dir}")
        return 2
    cohort: dict | None = None
    if args.cohort_json is not None:
        import json

        cohort = json.loads(Path(args.cohort_json).read_text())

    # Base kwargs: from a --config reporting block when given (parity with the
    # training hook), else the plain CLI defaults.
    config_settings = None
    kwargs: dict = {
        "task": "default",
        "method_name": None,
        "out_subdir": "report",
        "seed": args.seed,
        "dataset_version": args.dataset_version,
    }
    if args.config is not None:
        from spectramr.config.settings import TrainingSettings

        settings = TrainingSettings.from_yaml(str(args.config))
        _apply_log_level(settings)
        rep = getattr(settings, "reporting", None)
        if rep is not None:
            _v = lambda x: getattr(x, "value", x)  # noqa: E731 — enum→str unwrap
            kwargs.update(
                task=_v(getattr(rep, "task", "default")),
                style=_v(getattr(rep, "style", "nature")),
                formats=tuple(getattr(rep, "formats", ["pdf", "png"])),
                dpi=getattr(rep, "dpi", 600),
                panel_labels=getattr(rep, "panel_labels", True),
                method_name=getattr(rep, "method_name", None),
                # NOTE: reporting.figures is deliberately NOT inherited here — the
                # `report` command is the plotting SSOT and renders ALL applicable
                # figures by default (data-less ones soft-skip). Use --figures to
                # opt into a subset. The end-of-training hook still honours
                # reporting.figures per-run (that is a deliberate per-run scope).
                tables_=getattr(rep, "tables", None),
                metrics=getattr(rep, "metrics", None),
                hyperparameters=getattr(rep, "hyperparameters", None),
                extra_runs=getattr(rep, "extra_runs", None),
                out_subdir=getattr(rep, "out_subdir", "report"),
                emit_manifest=getattr(rep, "emit_manifest", True),
                submission_bundle=getattr(rep, "submission_bundle", False),
                tikz=getattr(rep, "tikz", False),
                qc_figures=getattr(rep, "qc_figures", True),
                html_report=getattr(rep, "html_report", True),
                interactive=getattr(rep, "interactive", True),
                cohort=getattr(rep, "cohort", None),
            )
        config_settings = settings

    if kwargs.get("seed") is None:
        kwargs["seed"] = _recorded_seed(exp_dir, config_settings)

    # Explicit CLI overrides win over the config block.
    if args.task is not None:
        kwargs["task"] = args.task
    if args.out_subdir is not None:
        kwargs["out_subdir"] = args.out_subdir
    if args.method is not None:
        kwargs["method_name"] = args.method
    if cohort is not None:
        kwargs["cohort"] = cohort
    if args.html is not None:
        kwargs["html_report"] = args.html
    if args.qc is not None:
        kwargs["qc_figures"] = args.qc
    if getattr(args, "interactive", None) is not None:
        kwargs["interactive"] = args.interactive
    if getattr(args, "figures", None):
        kwargs["figures"] = [f.strip() for f in args.figures.split(",") if f.strip()]

    if getattr(args, "style", None) is not None:
        kwargs["style"] = args.style
    kwargs["view"] = getattr(args, "view", "selected")

    if getattr(args, "compare", False):
        return _report_compare(args, kwargs)

    # Batch mode: --exp-dir is a cohort root; report every run under it and
    # write a linking index.html dashboard. Per-run failures don't abort the batch.
    if getattr(args, "recursive", False):
        from spectramr.infrastructure.reporting import generate_reports

        kwargs.pop("method_name", None)  # per-run name applied inside
        batch = generate_reports(exp_dir, **kwargs)
        if batch["n_runs"] == 0:
            print(f"No run directories found under {exp_dir}")
            return 0
        print(f"Generated {batch['n_ok']}/{batch['n_runs']} report(s) under {exp_dir}")
        if batch["index"] is not None:
            print(f"Index: {batch['index']}")
        return 0 if batch["n_ok"] == batch["n_runs"] else 1

    kwargs["method_name"] = kwargs.get("method_name") or exp_dir.name
    result = generate_report(exp_dir, **kwargs)
    n_fig = sum(1 for v in result["figures"].values() if v is not None)
    n_tab = sum(1 for v in result["tables"].values() if v is not None)
    print(f"Wrote {n_fig} figure(s) and {n_tab} table(s) to {result['out_dir']}")
    print(f"Summary: {result['summary']}")
    print(f"View it in the hub: spectramr report -e {args.exp_dir} --dashboard")
    return 0

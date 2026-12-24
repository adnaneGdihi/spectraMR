"""Cross-run modes of ``spectramr report``: dashboard, compare and contrasts."""

import argparse


def _metric_flags(args: argparse.Namespace) -> dict:
    """``--metrics`` / ``--phases`` / ``--max-panels`` / ``--train-window`` as keyword arguments."""
    out: dict = {}
    if getattr(args, "metrics", None):
        out["metrics"] = (
            "all"
            if args.metrics == "all"
            else [m.strip() for m in args.metrics.split(",") if m.strip()]
        )
    if getattr(args, "phases", None):
        out["phases"] = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    out["max_panels"] = getattr(args, "max_panels", 12)
    out["train_window"] = getattr(args, "train_window", 50)
    return out


# Flags each cross-run mode never reads; passing one is an error, not a no-op (pitfall 15).
_SWITCHES = frozenset({"recursive", "compare", "catalog"})


_UNREAD_UNDER_COMPARE = (
    "task",
    "method",
    "seed",
    "dataset_version",
    "cohort_json",
    "interactive",
    "qc",
    "recursive",
    "html",
)


_UNREAD_UNDER_CONTRASTS = (
    *_UNREAD_UNDER_COMPARE,
    "figures",
    "config",
    "arms",
    "labels",
    "out_subdir",
)


_UNREAD_UNDER_DASHBOARD = (
    *_UNREAD_UNDER_CONTRASTS,
    "compare",
    "catalog",
    "baseline",
    "metrics",
    "phases",
    "only",
    "contrasts",
    "contrast_pairs",
    "results_root",
    "style",
)


def _report_dashboard(args: argparse.Namespace) -> int:
    """``report --dashboard``: the campaign hub over one campaign or a tree of campaigns."""
    from spectramr.infrastructure.reporting.hub import build_hub, build_run_page
    from spectramr.infrastructure.reporting.hub.discover import is_run

    if (rc := _unread_flags(args, _UNREAD_UNDER_DASHBOARD, "--dashboard")) is not None:
        return rc
    if args.exp_dir is None or not args.exp_dir.is_dir():
        print(f"error: --dashboard needs an existing --exp-dir, got {args.exp_dir}")
        return 2
    root = args.exp_dir.resolve()
    if args.sync_mlflow:
        from spectramr.infrastructure.reporting.hub.mlflow_sync import sync

        hub = (args.out_root or (root / "report" / "hub" if is_run(root) else root)).resolve()
        res = sync(root, hub, args.tracking_uri)
        print(
            f"MLflow: {res['synced']} runs synced, {res['unchanged']} unchanged ({res['tracking_uri']})"
        )
    if is_run(root):  # one run: its page goes to <run>/report/hub unless --out-root says otherwise
        page = build_run_page(root, args.out_root.resolve() if args.out_root else None)
    else:
        page = build_hub(root, (args.out_root or args.exp_dir).resolve())
    print(f"Dashboard: {page}")
    return 0


def _unread_flags(args: argparse.Namespace, names: tuple[str, ...], mode: str) -> int | None:
    # None is "not given" for every flag except the store_true switches, whose default is False.
    given = [
        f"--{n.replace('_', '-')}"
        for n in names
        if getattr(args, n, None) is not None and not (n in _SWITCHES and not getattr(args, n))
    ]
    if not given:
        return None
    print(
        f"error: {mode} does not read {', '.join(given)}; drop them or report each run on its own"
    )
    return 2


def _report_compare(args: argparse.Namespace, kwargs: dict) -> int:
    """``report --compare``: the cross-run report over the arms under --exp-dir."""
    from spectramr.infrastructure.reporting.comparison import generate_comparison

    if (rc := _unread_flags(args, _UNREAD_UNDER_COMPARE, "--compare")) is not None:
        return rc
    runs = list(args.arms) if args.arms else [args.exp_dir]
    labels = [s.strip() for s in args.labels.split(",")] if args.labels else None
    out_dir = args.exp_dir / (args.out_subdir or "comparison")
    result = generate_comparison(
        runs,
        out_dir,
        labels=labels,
        baseline=args.baseline,
        view=args.view,
        style=kwargs.get("style", "nature"),
        formats=tuple(kwargs.get("formats", ("pdf", "png"))),
        dpi=kwargs.get("dpi", 600),
        figures=kwargs.get("figures"),
        **_metric_flags(args),
    )
    n_fig = sum(1 for v in result["figures"].values() if v is not None)
    print(f"Compared {len(result['arms'])} arms: {', '.join(result['arms'])}")
    print(f"Wrote {n_fig} figure(s) to {result['out_dir']}")
    print(f"Summary: {result['summary']}")
    print(f"View it in the hub: spectramr report -e {args.exp_dir} --dashboard")
    return 0


def _report_contrasts(args: argparse.Namespace) -> int:
    """``report --contrasts``: one self-contained folder per declared comparison."""
    from spectramr.infrastructure.reporting.comparison.contrast_folder import write_contrasts
    from spectramr.infrastructure.reporting.comparison.contrasts import load_contrast_set

    if (rc := _unread_flags(args, _UNREAD_UNDER_CONTRASTS, "--contrasts")) is not None:
        return rc
    only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    if args.contrasts is not None and args.contrast_pairs is not None:
        print("error: give --contrasts (a file) or --contrast-pairs (a cohort), not both")
        return 2
    if args.contrasts is not None:
        contrast_set, out_root = load_contrast_set(args.contrasts), args.out_root
    else:
        from spectramr.infrastructure.reporting.comparison.cohort_contrasts import cohort_contrasts

        if args.exp_dir is None:
            print("error: --contrast-pairs reads the cohort at --exp-dir")
            return 2
        contrast_set = cohort_contrasts(
            args.exp_dir, mode=args.contrast_pairs, baseline=args.baseline, view=args.view
        )
        out_root = args.out_root or args.exp_dir / "contrasts"
    if out_root is None:
        print("error: --contrasts needs --out-root, the directory the contrast folders go in")
        return 2
    flags = _metric_flags(args)
    if "metrics" in flags:
        every = flags["metrics"] == "all"
        contrast_set = contrast_set.model_copy(
            update={"metrics": None if every else tuple(flags["metrics"])}
        )
    results = write_contrasts(
        contrast_set,
        out_root,
        only=only,
        phases=flags.get("phases"),
        train_window=flags["train_window"],
        max_panels=flags["max_panels"],
        results_root=args.results_root,
        style=args.style or "nature",
    )
    for r in results:
        print(f"{r.name}: {len(r.arms)} arms vs {r.baseline}, {r.n_tests} test(s) -> {r.folder}")
        for u in r.unavailable:
            print(f"  not tested: {u['variant']} on {u['metric']}: {u['reason']}")
    return 0

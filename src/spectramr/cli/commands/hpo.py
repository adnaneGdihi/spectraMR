"""``spectramr hpo``."""

import argparse
import sys


def _print_check(resolved) -> None:
    s = resolved.study
    print(f"study      : {resolved.study_path}")
    print(f"base arm   : {resolved.base_path}  ({resolved.strategy_cls.__name__})")
    print("objective  : " + ", ".join(f"{o.metric} ({o.direction})" for o in s.objective))
    print(f"space      : {len(resolved.space)} parameter(s)")
    for path, spec in resolved.space.items():
        rng = (
            f"choices={list(spec.choices)}"
            if spec.kind == "categorical"
            else f"[{spec.low}, {spec.high}]"
        )
        print(f"  {path}: {spec.kind} {rng}")
    controls = resolved.manifest()
    print(f"controls   : {controls['effective_controls']}")
    print(f"defaulted  : {controls['controls_defaulted']}")


def hpo_cmd(args: argparse.Namespace) -> int:
    """Run (or ``--check``) a study. A refusal prints its message and exits 2; nothing is swallowed."""
    from pydantic import ValidationError

    from spectramr.application.hpo.validation import HPOSearchSpaceError
    from spectramr.config.schemas.hpo_study import HPOStudySchema
    from spectramr.pipelines.hpo import check_hpo, export_hpo, run_hpo, write_pilot_hpo

    try:
        study = HPOStudySchema.from_yaml(str(args.study)).with_overrides(
            num_trials=args.num_trials,
            timeout_hours=args.timeout_hours,
            output_dir=args.output_dir,
        )
        if args.trial is not None and args.export_best is None:
            raise ValueError("--trial selects what --export-best exports; pass --export-best DEST.")
        if args.export_best is not None:
            print(f"wrote {export_hpo(study, args.study, args.export_best, args.trial, args.seed)}")
            return 0
        if args.write_pilot is not None:
            print(f"wrote {write_pilot_hpo(study, args.study, args.write_pilot, args.seed)}")
            return 0
        if args.check:
            _print_check(check_hpo(study, args.study, args.seed))
            return 0
        result = run_hpo(study, args.study, args.seed)
    except (HPOSearchSpaceError, ValidationError, FileNotFoundError, ValueError) as exc:
        print(f"hpo: {exc}", file=sys.stderr)
        return 2

    best = [t for t in result.study.trials if t.state.name == "COMPLETE"]
    print(f"\nstudy {args.study.name}: {len(result.study.trials)} trial(s), {len(best)} complete")
    print(f"results in {result.output_dir}")
    return 0 if best else 1

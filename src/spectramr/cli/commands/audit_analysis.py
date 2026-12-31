"""``spectramr audit`` on an analysis YAML (``analysis:``)."""

import argparse

from spectramr.cli.commands.audit_operation import _emit, _fail_record


def _audit_analysis(args: argparse.Namespace, config_path: str) -> int:
    """The declaration alone: steps, options, kinds and the library. ``analyse --check`` also reads
    the files' headers. Exit 0 pass / 2 fail."""
    from spectramr.infrastructure.analysis.plan import load_plan

    try:
        plan = load_plan(config_path)
    except Exception as exc:
        hint = "Fix the analysis YAML; `spectramr analyse --list` shows every step."
        _emit(args, config_path, [_fail_record(config_path, "schema", str(exc), hint)])
        return 2
    chain = " -> ".join(step.key for step in plan.steps)
    record = {
        "tier": 0, "category": "schema", "passed": True, "severity": "info",
        "config_path": config_path, "message": f"analysis resolves: {chain}",
    }  # fmt: skip
    _emit(args, config_path, [record])
    return 0

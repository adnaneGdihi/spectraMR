"""SPEC-LIFECYCLE-001 X3: ``spectramr checkpoint-op run <yaml>`` parses and dispatches to the runner."""

import argparse
import subprocess
import sys
from pathlib import Path

from spectramr.cli.app import build_parser
from spectramr.cli.commands import checkpoint_op


def test_parser_accepts_checkpoint_op_run():
    args = build_parser().parse_args(["checkpoint-op", "run", "x.yaml"])
    assert (args.command, args.checkpoint_op_command, args.config) == ("checkpoint-op", "run", Path("x.yaml"))
    assert args.func is checkpoint_op.checkpoint_op_run


def test_handler_runs_one_operation(monkeypatch):
    seen = []

    class _Report:
        def model_dump(self, mode):
            return {}

    monkeypatch.setattr(
        "spectramr.infrastructure.checkpoint_ops.runner.run_operation",
        lambda path, **kwargs: seen.append(path) or type("R", (), {"report": _Report()})(),
    )
    args = argparse.Namespace(config="x.yaml", source=[], run_dir=None)
    assert checkpoint_op.checkpoint_op_run(args) == 0
    assert seen == [Path("x.yaml")]


def test_building_the_parser_does_not_import_the_runner_or_torch():
    code = (
        "import sys; from spectramr.cli.app import build_parser; build_parser();"
        "print('torch' in sys.modules, 'spectramr.infrastructure.checkpoint_ops.runner' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_the_verb_is_not_a_launch_pipeline_verb_yet():
    from spectramr.cli.manifest_dispatch import validate_verb_plan

    assert validate_verb_plan("checkpoint-op", resume=False, overrides=False) is not None

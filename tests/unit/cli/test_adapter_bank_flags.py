"""SPEC-LIFECYCLE-001 F11: the ``infer`` flags that declare the bank."""

import argparse

import pytest

from spectramr.cli.adapter_bank_flags import (
    ADAPTER_BANK_FLAGS,
    adapter_bank_from_args,
    add_adapter_bank_flags,
)
from spectramr.cli.flag_refusal import refuse_flags

pytestmark = pytest.mark.unit


def _args(*argv):
    p = argparse.ArgumentParser()
    add_adapter_bank_flags(p)
    return p.parse_args(argv)


def test_no_flag_declares_no_bank():
    assert adapter_bank_from_args(_args()) is None


def test_the_flags_build_the_frozen_config():
    cfg = adapter_bank_from_args(
        _args(
            "--adapter-bank",
            "d",
            "--adapter-match",
            "field",
            "vendor",
            "--adapter-override",
            "x.pt",
        )
    )
    assert (cfg.path, [a.value for a in cfg.match_on], cfg.override) == (
        "d",
        ["field", "vendor"],
        "x.pt",
    )


def test_a_bank_without_match_axes_and_a_stray_flag_raise():
    with pytest.raises(ValueError, match="needs --adapter-match"):
        adapter_bank_from_args(_args("--adapter-bank", "d"))
    with pytest.raises(ValueError, match="needs --adapter-bank"):
        adapter_bank_from_args(_args("--adapter-override", "x.pt"))


def test_an_unknown_axis_is_refused_by_the_parser():
    with pytest.raises(SystemExit):
        _args("--adapter-bank", "d", "--adapter-match", "scanner_colour")


def test_a_route_that_ignores_the_bank_refuses_it():
    with pytest.raises(SystemExit, match="--test-split"):
        refuse_flags(
            _args("--adapter-bank", "d", "--adapter-match", "field"),
            "--test-split",
            ADAPTER_BANK_FLAGS,
        )
    refuse_flags(_args(), "--test-split", ADAPTER_BANK_FLAGS)


def _cold(code: str):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    env["SPECTRAMR_SUPPRESS_CLINICAL_WARNING"] = "1"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)


def test_cli_entry_import_skips_schema_package_and_torch():
    r = _cold(
        "import sys, spectramr.cli.app\n"
        "bad = [m for m in ('spectramr.config.schemas', 'torch') if m in sys.modules]\n"
        "assert not bad, bad"
    )
    assert r.returncode == 0, r.stderr


def test_root_help_runs_without_schema_package():
    r = _cold(
        "import sys\nfrom spectramr.cli.app import main\n"
        "sys.argv = ['spectramr', '--help']\n"
        "try:\n    main()\nexcept SystemExit as e:\n    assert e.code in (0, None)\n"
        "assert 'spectramr.config.schemas' not in sys.modules"
    )
    assert r.returncode == 0, r.stderr
    assert "usage: spectramr" in r.stdout

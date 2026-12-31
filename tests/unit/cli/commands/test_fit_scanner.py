"""The arguments of ``spectramr fit-scanner``; the run itself is in ``tests/unit/pipelines``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from spectramr.cli.commands.fit_scanner import UNKNOWN_NAMES, attach_subparsers
from spectramr.infrastructure.physics.scan_unknowns import UNKNOWNS
from spectramr.pipelines.fit_scanner import DEFAULT_UNKNOWNS


def _parse(*extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    attach_subparsers(parser.add_subparsers())
    return parser.parse_args(["fit-scanner", "-i", "a.h5", "-o", "out", *extra])


def test_the_names_offered_are_those_of_the_physics():
    assert set(UNKNOWN_NAMES) == set(UNKNOWNS)
    assert _parse().fit is None and set(DEFAULT_UNKNOWNS) <= set(UNKNOWNS)


def test_a_sequence_file_is_named_by_its_contrast(capsys):
    assert _parse("--sequence", "t1w=x/a.seq").sequence == [("t1w", Path("x/a.seq"))]
    with pytest.raises(SystemExit):
        _parse("--sequence", "a.seq")
    assert "CONTRAST=FILE.seq" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _parse("--fit", "shim")

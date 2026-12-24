"""The reverse-loop flags live in ``inference_dispatch_reverse``."""

from __future__ import annotations

import argparse

import pytest

from spectramr.cli.inference_dispatch_reverse import (
    REVERSE_MODE_CHOICES,
    add_reverse_override_flags,
    add_reverse_read_flags,
)


def test_override_flags_accept_a_known_mode_and_default_to_none() -> None:
    parser = argparse.ArgumentParser()
    add_reverse_override_flags(parser, "the checkpoint")
    assert parser.parse_args([]).reverse_mode is None
    args = parser.parse_args(["--reverse-mode", "additive", "--reverse-observed-input", "state"])
    assert (args.reverse_mode, args.reverse_observed_input) == ("additive", "state")


def test_read_flags_refuse_an_unknown_mode() -> None:
    parser = argparse.ArgumentParser()
    add_reverse_read_flags(parser)
    assert "additive" in REVERSE_MODE_CHOICES
    with pytest.raises(SystemExit):
        parser.parse_args(["--reverse-mode", "not_a_mode"])

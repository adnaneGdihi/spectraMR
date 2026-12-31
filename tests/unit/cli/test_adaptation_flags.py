"""``--adapt-*`` and ``--chain`` on the command line."""

from __future__ import annotations

import pytest

from spectramr.cli.adaptation_flags import adaptation_from_args
from spectramr.cli.app import build_parser

INFER = ["infer", "--input", "x", "--output", "y"]
GOOD = ["--adapt-objective", "replay", "--adapt-steps", "3", "--adapt-lr", "1e-3"]


def _args(*more: str):
    return build_parser().parse_args([*INFER, *more])


def test_the_flags_make_the_adaptation() -> None:
    assert adaptation_from_args(_args("--checkpoint", "a")) is None
    found = adaptation_from_args(_args("--checkpoint", "a", *GOOD, "--adapt-params", "head", "dc"))
    assert (found.objective, found.steps, found.learning_rate) == ("replay", 3, 1e-3)
    assert found.parameters == ("head", "dc")


def test_a_part_of_the_flags_is_refused() -> None:
    with pytest.raises(SystemExit, match="--adapt-steps needs --adapt-objective"):
        adaptation_from_args(_args("--checkpoint", "a", "--adapt-steps", "3"))
    with pytest.raises(SystemExit, match="needs --adapt-lr"):
        adaptation_from_args(_args("--checkpoint", "a", *GOOD[:4]))
    with pytest.raises(SystemExit):
        _args("--checkpoint", "a", "--adapt-objective", "guess")


def test_a_run_has_a_checkpoint_or_a_chain() -> None:
    for wrong in ([], ["--checkpoint", "a", "--chain", "b"]):
        with pytest.raises(SystemExit):
            _args(*wrong)
    args = _args("--chain", "b", "--config", "c", *GOOD)
    with pytest.raises(SystemExit, match=r"--adapt-objective.*--config is not read with --chain"):
        args.func(args)


def test_serve_takes_one_source_and_saves_only_what_a_model_served(caplog) -> None:
    parse = build_parser().parse_args
    for wrong in (
        ["serve", "--model", "a", "--chain", "b"],
        ["serve", "--reconstruction", "zero_filled", "--save-sessions", "d"],
        ["serve", "--chain", "b", "--config", "c"],
    ):
        args = parse(wrong)
        assert args.func(args) == 2
    args = parse(["serve", "--reconstruction", "zero_filled", *GOOD])
    with pytest.raises(SystemExit, match="is not read with --reconstruction"):
        args.func(args)
    assert parse(["serve", "--model", "a"]).save_sessions is None

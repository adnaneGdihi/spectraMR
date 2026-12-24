"""Characterisation golden: the ``spectramr`` argument-parser tree.

Pins every subcommand (nested ones included, aliases separately) and, per command,
each argument's option strings, ``dest``, stringified default, action class, ``choices``,
``nargs``, ``required``, ``type``, ``const`` and mutually-exclusive group, the handler each
parser binds with ``set_defaults(func=...)`` and the ordered subcommand names, so the split
of ``cli/app.py`` keeps the command line users and sbatch scripts type. The help text is
pinned as one SHA-256 per parser in ``help_hashes.json`` (``COLUMNS=100``).
That ``build_parser`` stays torch-free is guarded by
``tests/unit/cli/test_startup_budget.py::test_build_parser_is_torch_free``.
"""

from __future__ import annotations

import argparse
import enum
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, golden_json, pin_environment

GOLDEN = GOLDEN_ROOT / "cli" / "parser_tree.json"
HELP_GOLDEN = GOLDEN_ROOT / "cli" / "help_hashes.json"


def _stringify(value: Any, cwd: str) -> str:
    if callable(value) and not isinstance(value, type) and hasattr(value, "__qualname__"):
        return f"<callable {value.__qualname__}>"
    if isinstance(value, type):
        return f"<type {value.__qualname__}>"
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, (set, frozenset)):
        return repr(sorted(map(str, value)))
    return repr(value).replace(cwd, "<CWD>")


def _facets(action: argparse.Action, parser: argparse.ArgumentParser, cwd: str) -> list[Any]:
    group = next(
        (i for i, g in enumerate(parser._mutually_exclusive_groups) if action in g._group_actions),
        None,
    )
    choices = None if action.choices is None else sorted(map(str, action.choices))
    type_name = getattr(action.type, "__qualname__", None) if action.type else None
    return [
        type(action).__name__,
        choices,
        _stringify(action.nargs, cwd),
        action.required,
        type_name,
        _stringify(action.const, cwd),
        group,
    ]


def _walk(parser: argparse.ArgumentParser, path: str, cwd: str, out: dict) -> None:
    rows: list[list[Any]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            names = list(action.choices)
            rows.append(["<subcommands>", action.dest, _stringify(action.required, cwd), names])
            for name, sub in action.choices.items():
                _walk(sub, f"{path} {name}".strip(), cwd, out)
            continue
        default = "<version>" if isinstance(action, argparse._VersionAction) else action.default
        rows.append(
            [
                "|".join(action.option_strings) or "<positional>",
                action.dest,
                default if default == "<version>" else _stringify(default, cwd),
                _facets(action, parser, cwd),
            ]
        )
    func = parser._defaults.get("func")
    rows.append(["<set_defaults>", "func", _stringify(func, cwd) if func else "None"])
    out[path or "<root>"] = rows


def _parsers(parser: argparse.ArgumentParser, path: str, out: dict) -> None:
    out[path or "<root>"] = parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                _parsers(sub, f"{path} {name}".strip(), out)


def _build(mutate: Callable[[argparse.ArgumentParser], None] | None = None):
    from spectramr.cli.app import build_parser

    parser = build_parser()
    if mutate is not None:
        mutate(parser)
    return parser


def _tree(mutate: Callable[[argparse.ArgumentParser], None] | None = None) -> dict:
    out: dict[str, list[list[Any]]] = {}
    _walk(_build(mutate), "", str(Path.cwd()), out)
    return out


def _help_hashes(mutate: Callable[[argparse.ArgumentParser], None] | None = None) -> dict:
    parsers: dict[str, argparse.ArgumentParser] = {}
    _parsers(_build(mutate), "", parsers)
    cwd = str(Path.cwd())
    return {
        path: hashlib.sha256(p.format_help().replace(cwd, "<CWD>").encode()).hexdigest()
        for path, p in parsers.items()
    }


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pin_environment(monkeypatch, tmp_path)
    monkeypatch.setenv("COLUMNS", "100")


def test_parser_tree_matches_golden(pinned) -> None:
    expected = golden_json(GOLDEN, _tree)
    got = _tree()
    missing = sorted(set(expected) - set(got))
    added = sorted(set(got) - set(expected))
    assert not missing and not added, (
        f"subcommands removed: {missing}; added: {added}. {REGEN_HINT}"
    )
    drift = {cmd: got[cmd] for cmd in expected if got[cmd] != expected[cmd]}
    assert not drift, f"arguments changed under {sorted(drift)}. {REGEN_HINT}"


def test_golden_comparison_can_fail(pinned, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 15: a renamed option on one subcommand must turn the comparison red."""
    expected = golden_json(GOLDEN, _tree)
    original = argparse.ArgumentParser.add_argument

    def renaming(self, *args, **kwargs):
        args = tuple("--config-planted" if a == "--config" else a for a in args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(argparse.ArgumentParser, "add_argument", renaming)
    assert _tree() != expected


def test_help_text_matches_golden(pinned) -> None:
    expected = golden_json(HELP_GOLDEN, _help_hashes)
    got = _help_hashes()
    assert sorted(got) == sorted(expected), f"parsers differ. {REGEN_HINT}"
    drift = sorted(p for p in expected if got[p] != expected[p])
    assert not drift, f"help text, group titles or ordering changed under {drift}. {REGEN_HINT}"


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))


def _swap_handlers(parser: argparse.ArgumentParser) -> None:
    subs = _subparsers(parser).choices
    a, b = subs["train"], subs["sanity_check"]
    a._defaults["func"], b._defaults["func"] = b._defaults["func"], a._defaults["func"]


def _drop_choices(parser: argparse.ArgumentParser) -> None:
    for sub in _subparsers(parser).choices.values():
        for action in sub._actions:
            if action.option_strings and action.choices:
                action.choices = None
                return
    raise AssertionError("no option with choices to drop")


def _reorder_subcommands(parser: argparse.ArgumentParser) -> None:
    sp = _subparsers(parser)
    names = list(sp.choices)
    names[0], names[1] = names[1], names[0]
    sp.choices = {n: sp.choices[n] for n in names}


def _edit_help(parser: argparse.ArgumentParser) -> None:
    sub = _subparsers(parser).choices["train"]
    sub._actions[1].help = "planted help text"


@pytest.mark.parametrize(
    "mutate", [_swap_handlers, _drop_choices, _reorder_subcommands], ids=lambda f: f.__name__
)
def test_parser_golden_catches_planted_structure_changes(pinned, mutate) -> None:
    """Rule 15: each facet the tree pins must turn red when one hand-move slip plants it."""
    assert _tree(mutate) != golden_json(GOLDEN, _tree)


@pytest.mark.parametrize("mutate", [_edit_help, _reorder_subcommands], ids=lambda f: f.__name__)
def test_help_golden_catches_planted_changes(pinned, mutate) -> None:
    assert _help_hashes(mutate) != golden_json(HELP_GOLDEN, _help_hashes)

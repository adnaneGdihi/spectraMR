"""``resolve_distributed_backend`` matches the proven process-group backend model.

Every ``--backend`` x ``parallel.backend`` x device combination is enumerated, case
variants and an unknown backend included. Each device's native backend comes from the live
``backend_for(device).collective_backend()``; backend names are classified exactly, as the
function compares them.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, cases_program, plant

from spectramr.core.device_backend import backend_for
from spectramr.infrastructure.distributed import backend as pgb

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "process_group_backend" / "model.bend"

_ABSENT = object()
# The proven model knows the three lower-case names. Other spellings and unknown names are refused
# before the model's decision (owner decision 2026-11-29; see the two tests below).
CLI = [None, "", "nccl", "gloo", "mpi"]
CONFIG = [_ABSENT, None, "nccl", "gloo", "mpi"]
DEVICES = [None, "cuda", "cuda:1", "cpu", "mps"]
CASES = list(itertools.product(CLI, CONFIG, DEVICES))

BK = {"nccl": 1, "gloo": 2, "mpi": 3}
OTHER, REFUSED = 4, 99
SRC = {"cli": 1, "config": 2, "device": 3, "default": 9}


def _bk(name: str) -> int:
    return BK.get(name, OTHER)


def _config(raw: object) -> SimpleNamespace:
    return (
        SimpleNamespace()
        if raw is _ABSENT
        else SimpleNamespace(parallel=SimpleNamespace(backend=raw))
    )


def _python_side(case, resolve=pgb.resolve_distributed_backend) -> int:
    cli, cfg, device = case
    try:
        backend, source = resolve(_config(cfg), cli, device=device)
    except ValueError:
        return REFUSED
    return 10 * _bk(backend) + SRC[source]


_BK = {1: "M.Nccl{}", 2: "M.Gloo{}", 3: "M.Mpi{}", OTHER: "M.Other{}"}


def _decl(raw: object) -> str:
    return "M.Undeclared{}" if raw is None or raw is _ABSENT else f"M.Declared{{{_BK[_bk(raw)]}}}"


def _bend_call(case) -> str:
    cli, cfg, device = case
    cli_decl = "M.Undeclared{}" if not cli else _decl(cli)
    if device is None:
        dv = "M.NoDevice{}"
    else:
        dv = f"M.Device{{{_BK[_bk(backend_for(device).collective_backend())]}}}"
    return f"out(M.decide({cli_decl}, {_decl(cfg)}, {dv}))"


_OUT = (
    "def bk(b: M.Bk) -> U32:\n  match b:\n"
    "    case M.Nccl{}:\n      10\n    case M.Gloo{}:\n      20\n"
    "    case M.Mpi{}:\n      30\n    case M.Other{}:\n      40\n"
    "def src(s: M.Src) -> U32:\n  match s:\n"
    "    case M.Cli{}:\n      1\n    case M.Config{}:\n      2\n    case M.Native{}:\n      3\n"
    "def out(r: M.Res) -> U32:\n  match r:\n"
    "    case M.Use{+b, +s}:\n      U32.add(bk(b), src(s))\n"
    f"    case M.Refused{{}}:\n      {REFUSED}\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [_bend_call(c) for c in CASES]
    return bend_cases("process_group_backend", cases_program(calls, defs=_OUT), model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side, {REFUSED, 11, 21, 31, 12, 22, 32, 13, 23})
    natives = {d: backend_for(d).collective_backend() for d in ("cuda", "cpu", "mps")}
    assert natives == {"cuda": "nccl", "cpu": "gloo", "mps": "gloo"}
    assert sorted(pgb._PORTABLE) == ["gloo", "mpi"]


def test_backend_names_are_case_insensitive() -> None:
    """Owner decision 2026-11-29: ``GLOO`` and ``gloo`` are one backend, in both functions."""
    assert pgb.resolve_distributed_backend(_config(None), "GLOO", device="cuda") == ("gloo", "cli")
    assert not pgb.runs_on_device("GLOO")
    assert pgb.runs_on_device("NCCL")


@pytest.mark.parametrize("device", [None, "cuda", "cpu"])
def test_an_unknown_backend_is_refused_with_or_without_a_device(device) -> None:
    """Owner decision 2026-11-29: ``ucc`` never reaches ``init_process_group``. Outside the proven
    model's domain; the proposed law text is in PROPOSED_LAWS.md and is not yet proved."""
    with pytest.raises(ValueError, match="is not a process-group backend"):
        pgb.resolve_distributed_backend(_config("ucc"), None, device=device)


_MUTANTS = {
    "device_check_dropped": (
        "elif backend not in _PORTABLE and backend != native:",
        "elif False:",
    ),
    "config_backend_unchecked": (
        "if device is not None:",
        'if device is not None and source == "cli":',
    ),
    "gloo_not_portable": (
        '_PORTABLE = frozenset({"gloo", "mpi"})',
        '_PORTABLE = frozenset({"mpi"})',
    ),
    "mpi_not_portable": (
        '_PORTABLE = frozenset({"gloo", "mpi"})',
        '_PORTABLE = frozenset({"gloo"})',
    ),
    "native_backend_refused": (
        "elif backend not in _PORTABLE and backend != native:",
        "elif backend not in _PORTABLE:",
    ),
    "undeclared_defaults_to_nccl": (
        'backend, source = native, "device"',
        'backend, source = "nccl", "device"',
    ),
    # The pre-change default: nothing declared meant nccl, device or not.
    "no_device_defaults_to_nccl": (
        'backend, source = None, "default"',
        'backend, source = "nccl", "default"',
    ),
    "config_wins_over_cli": ("if cli_backend:", "if cli_backend and declared is None:"),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side) -> None:
    mutant = plant(pgb, *_MUTANTS[name], "resolve_distributed_backend")
    assert [_python_side(c, resolve=mutant) for c in CASES] != bend_side

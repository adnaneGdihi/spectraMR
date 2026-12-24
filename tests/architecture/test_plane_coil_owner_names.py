"""Fitness function: the plane path does not read the owner's coil handoff (data-layer ruling, M4).

The Python owner path decides at the loader whether it combines coils (``LOADER_CAN_COMBINE``,
``_COILS_AS``, ``CoilPlan.handoff``, ``CoilPlan.loader_reads_block`` in
``data/plane_spec/coil_plan.py``); the plane mounts the coil stage at the head of the item path
instead. Until the switch deletes the four names, the plane datasets (``data/plane/``) read none
of them, and ``data/plane_spec/`` reads ``handoff`` at exactly one site, the owner-shared read in
``build.py``, and none of the other three. M4Raw's ``loader_mode`` and ``_M4RAW_ACTS`` stay until
M8e and are not counted here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._fitness_lib import REPO_ROOT, _parse

pytestmark = pytest.mark.architecture

NAMES = frozenset({"LOADER_CAN_COMBINE", "_COILS_AS", "handoff", "loader_reads_block"})
PLANE = "src/spectramr/data/plane"
PLANE_SPEC = "src/spectramr/data/plane_spec"
#: The one ``handoff`` read the plane may make while the owner path lives.
SHARED_HANDOFF = ("src/spectramr/data/plane_spec/build.py", "handoff")
#: The owner defines the names, so it reads them by construction.
OWNER_FILE = "src/spectramr/data/plane_spec/coil_plan.py"


def reads(tree: ast.AST) -> list[str]:
    """Every read of one of ``NAMES``: a bare name, an attribute, an import or a ``getattr`` string."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in NAMES:
            found.append(node.attr)
        elif isinstance(node, ast.alias) and node.name in NAMES:
            found.append(node.name)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in NAMES
        ):
            found.append(node.args[1].value)
    return found


def scan(root: Path = REPO_ROOT) -> dict[str, list[str]]:
    """``rel path -> reads`` over the two plane packages, for every file with a read."""
    hits: dict[str, list[str]] = {}
    for pkg in (PLANE, PLANE_SPEC):
        for path in sorted((root / pkg).rglob("*.py")):
            tree = _parse(path)
            name = path.relative_to(root).as_posix()
            if name == OWNER_FILE:
                continue
            if tree is None:
                raise AssertionError(f"{name} does not parse; the gate cannot read it")
            found = reads(tree)
            if found:
                hits[name] = found
    return hits


def violations(hits: dict[str, list[str]]) -> list[str]:
    """What ``hits`` breaks: any read outside the one shared ``handoff``, or that read missing."""
    bad: list[str] = []
    shared_file, shared_name = SHARED_HANDOFF
    for name, found in hits.items():
        rest = list(found)
        if name == shared_file and shared_name in rest:
            rest.remove(shared_name)
        bad += [f"{name}: {n}" for n in rest]
    if shared_name not in hits.get(shared_file, []):
        bad.append(f"{shared_file}: the shared {shared_name} read is gone; retire this gate")
    return bad


def test_the_plane_reads_no_owner_coil_name_but_the_shared_handoff() -> None:
    bad = violations(scan())
    assert not bad, (
        "The plane mounts the coil stage at the head of the item path; it must not read the "
        f"owner's loader handoff (ruling M4): {bad}"
    )


_RED = {
    "bare_name": "x = LOADER_CAN_COMBINE['kspace']",
    "import": "from spectramr.data.plane_spec.coil_plan import _COILS_AS",
    "method": "ok = plan.loader_reads_block('kspace')",
    "getattr": "f = getattr(plan, 'handoff')",
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_each_planted_read_is_counted_once(shape) -> None:
    assert len(reads(ast.parse(_RED[shape]))) == 1


def test_a_planted_read_in_a_plane_dataset_turns_the_gate_red() -> None:
    hits = {SHARED_HANDOFF[0]: ["handoff"], f"{PLANE}/datasets/planted.py": ["loader_reads_block"]}
    assert violations(hits) == [f"{PLANE}/datasets/planted.py: loader_reads_block"]


def test_a_second_handoff_in_plane_spec_turns_the_gate_red() -> None:
    assert violations({SHARED_HANDOFF[0]: ["handoff", "handoff"]}) == [
        f"{SHARED_HANDOFF[0]}: handoff"
    ]


def test_the_shared_read_must_exist() -> None:
    assert violations({}) == [
        f"{SHARED_HANDOFF[0]}: the shared handoff read is gone; retire this gate"
    ]


def test_a_message_naming_the_handoff_is_not_a_read() -> None:
    assert reads(ast.parse("log('the loader handoff')")) == []

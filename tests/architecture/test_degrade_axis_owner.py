"""Only ``degradations/native_call.py`` runs a degradation axis on spectramr_io (W3-9)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.architecture

_SRC = Path(__file__).resolve().parents[2] / "src" / "spectramr"
_OWNER = "infrastructure/physics/degradations/native_call.py"
_SEAM = "degrade_axis"


def _uses_seam(source: str) -> bool:
    """Whether ``source`` imports, calls or reads the ``degrade_axis`` seam."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and any(a.name == _SEAM for a in node.names):
            return True
        if isinstance(node, ast.Attribute) and node.attr == _SEAM:
            return True
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == _SEAM:
            return True
    return False


def test_native_call_is_the_only_user_of_the_degrade_seam() -> None:
    users = {
        path.relative_to(_SRC).as_posix()
        for path in _SRC.rglob("*.py")
        if _uses_seam(path.read_text())
    }
    assert users == {_OWNER}


@pytest.mark.parametrize(
    "planted",
    [
        "from spectramr.infrastructure.physics.degrade_seam import degrade_axis",
        "from x import degrade_axis as run",
        "from spectramr.infrastructure.physics import degrade_seam\ndegrade_seam.degrade_axis()",
        "def f(degrade_axis):\n    return degrade_axis()",
    ],
    ids=["import", "aliased-import", "attribute", "bare-call"],
)
def test_a_planted_second_path_is_seen(planted: str) -> None:
    assert _uses_seam(planted)

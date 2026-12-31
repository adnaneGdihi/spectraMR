"""Every cross-field check of ``data.scanner_twin`` runs."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import scanner_twin_checks as module

SCHEMAS = Path(module.__file__).parent
SOURCE = SCHEMAS.parents[2]


def test_every_public_check_is_used() -> None:
    """A check that nothing names but its own module's ``def`` is a refusal that never fires."""
    text = "".join(p.read_text(encoding="utf-8") for p in (SOURCE / "config").rglob("*.py"))
    text += "".join(p.read_text(encoding="utf-8") for p in (SOURCE / "data").rglob("*.py"))
    for path in SCHEMAS.glob("scanner_twin*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("check_"):
                uses = re.findall(rf"(?<!def )(?<!\")\b{node.name}\b", text)
                assert uses, f"{path.name}: {node.name} is never run"


def test_the_checks_run_in_order_and_the_first_refusal_wins(monkeypatch) -> None:
    ran = []

    def refuse(config):
        raise ValueError("second")

    monkeypatch.setattr(module, "CHECKS", (ran.append, refuse, ran.append))
    with pytest.raises(ValueError, match="second"):
        module.check_references(SimpleNamespace())
    assert len(ran) == 1

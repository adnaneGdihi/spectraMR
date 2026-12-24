"""Gate: a caller that discards one half of ``build_dataloaders`` must say so with a flag.

``build_dataloaders`` builds the train loader or queue and the validation loader in one call.
A caller that unpacks ``_`` into the train slot throws the train half away and must pass
``val_only=True``; a caller that unpacks ``_`` (or ``_name``) into the validation slot must pass
``train_only=True``. Building the discarded half is the waste rule 26 forbids.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
SCANNED_ROOTS = ("src/spectramr", "scripts")


def _discarded(name: ast.expr) -> bool:
    return isinstance(name, ast.Name) and name.id.startswith("_")


def _flag_true(call: ast.Call, flag: str) -> bool:
    return any(
        kw.arg == flag and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in call.keywords
    )


def _discards_without_flag(source: str) -> list[int]:
    """Line numbers of ``build_dataloaders`` unpackings that drop a half without the flag."""
    bad: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        func = node.value.func
        if not (isinstance(func, ast.Attribute) and func.attr == "build_dataloaders"):
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Tuple) and len(target.elts) == 2):
            continue
        first, second = target.elts
        if isinstance(first, ast.Name) and first.id == "_" and not _flag_true(node.value, "val_only"):
            bad.append(node.lineno)
        if _discarded(second) and not _flag_true(node.value, "train_only"):
            bad.append(node.lineno)
    return bad


def test_every_discarding_caller_passes_the_matching_flag() -> None:
    offenders = []
    for root in SCANNED_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            for line in _discards_without_flag(path.read_text(encoding="utf-8")):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line}")
    assert offenders == []


@pytest.mark.parametrize(
    "source",
    [
        "_, loader = d.build_dataloaders()\n",
        "_, loader = d.build_dataloaders(val_only=False)\n",
        "_, loader = d.build_dataloaders(**kwargs)\n",
        "_, loader = (\n    DataPipelineDirector(cfg)\n    .build_dataloaders(num_workers=0)\n)\n",
        "train, _ = d.build_dataloaders()\n",
        "train_loader, _val = d.build_dataloaders(split_role=r)\n",
        "train, _ = d.build_dataloaders(val_only=True)\n",
    ],
)
def test_planted_discard_without_its_flag_is_flagged(source: str) -> None:
    assert _discards_without_flag(source) != []


@pytest.mark.parametrize(
    "source",
    [
        "_, loader = d.build_dataloaders(val_only=True)\n",
        "train, _ = d.build_dataloaders(train_only=True)\n",
        "train, _val = d.build_dataloaders(train_only=True)\n",
        "train, val = d.build_dataloaders()\n",
        "loader = d.build_dataloaders(val_only=True)\n",
    ],
)
def test_clean_shapes_are_not_flagged(source: str) -> None:
    assert _discards_without_flag(source) == []

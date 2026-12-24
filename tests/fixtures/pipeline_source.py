"""Source text of the training-pipeline family, wherever dev currently keeps it.

Tests that pin a literal in ``pipelines/train.py`` or ``training_loop.py`` read the text through
:func:`training_source`, so they follow the code when the files become the package
``pipelines/training/`` and a positive literal that moved still fails loudly.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import spectramr

_PIPELINES = Path(spectramr.__file__).resolve().parent / "pipelines"
_OLD_FILES: tuple[str, ...] = ()


def training_files(area: str | None = None) -> list[Path]:
    """The family's files; ``area`` narrows to one sub-package (``"loop"``, ``"validation"``)."""
    package = _PIPELINES / "training"
    if area is not None:
        root = package / area
        return sorted(root.rglob("*.py")) if root.is_dir() else []
    files = [_PIPELINES / name for name in _OLD_FILES if (_PIPELINES / name).is_file()]
    if package.is_dir():
        files += sorted(package.rglob("*.py"))
    return files


def training_source(area: str | None = None) -> str:
    """All of the family's source (or one area's) as a single string."""
    files = training_files(area)
    if not files:
        raise FileNotFoundError(f"no training pipeline source found (area={area!r})")
    return "\n".join(p.read_text(encoding="utf-8") for p in files)


def function_source(*names: str) -> str:
    """Source of the named module-level functions, wherever the family keeps them."""
    import ast

    wanted, found = set(names), []
    for path in training_files():
        text = path.read_text(encoding="utf-8")
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                found.append(ast.get_source_segment(text, node) or "")
                wanted.discard(node.name)
    if wanted:
        raise LookupError(f"not found in the training pipeline family: {sorted(wanted)}")
    return "\n".join(found)


_PHASE_CALL = re.compile(r"^\s*(?:\w+ = |return )?(\w+)\(run(?:, \w+)?\)\s*$")


def pipeline_source() -> str:
    """``run_training_pipeline`` with each phase call replaced by that phase's source, in call order.

    A test that pins the order or presence of a statement of the pipeline reads it from here, so it
    does not care which function of the family holds the statement.
    """
    out = []
    for line in function_source("run_training_pipeline").splitlines():
        match = _PHASE_CALL.match(line)
        try:
            body = function_source(match.group(1)) if match else None
        except LookupError:
            body = None
        indent = line[: len(line) - len(line.lstrip())]
        out.append(textwrap.indent(body, indent) if body else line)
    return "\n".join(out)

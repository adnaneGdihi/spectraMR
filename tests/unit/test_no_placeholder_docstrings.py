"""Gate: no machine-generated placeholder docstrings under the cleaned package areas.

A generator once stamped ``<name>.`` / ``Args:`` / ``x (T): Description.`` /
``Executes PyTorch tensor operations.`` blocks onto thousands of functions. They carry no
information, so an area listed in ``CLEANED_AREAS`` must stay free of them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "spectramr"

# Extend this list as each package area is cleaned; never remove an entry.
CLEANED_AREAS: tuple[str, ...] = (
    "models/generators",
    "models",
    "infrastructure",
    "data",
    "application",
    "pipelines",
    "cli",
    "shared",
    "tools",
    "exports",
    "core",
    "config",
    "domain",
)

_ARG_PLACEHOLDER = re.compile(r"^\*{0,2}\w+ \(.*\): (Description|Expected input tensor)\.$")
_RET_PLACEHOLDER = re.compile(
    r"^[^\s:][^:]*: (Description|Output tensor|Output tensor with shape matching the operation)\.$"
)
_FIXED = {
    "Executes PyTorch tensor operations.",
    "Supports Mixed Precision (AMP) and CUDA streams if configured in DataStagingService.",
}
_METHOD_FOR = re.compile(r"^\w+ method for \w+\.$")


def placeholder_lines(name: str, docstring: str) -> list[str]:
    """Return the lines of ``docstring`` that are generated placeholders."""
    hits = []
    for raw in docstring.splitlines():
        line = raw.strip()
        if (
            line in _FIXED
            or _ARG_PLACEHOLDER.match(line)
            or _RET_PLACEHOLDER.match(line)
            or _METHOD_FOR.match(line)
            or (line.endswith(".") and line[:-1].strip("_").lower() == name.strip("_").lower())
        ):
            hits.append(line)
    return hits


def scan(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                out.extend(
                    f"{path}:{node.lineno} {node.name}: {h}"
                    for h in placeholder_lines(node.name, doc)
                )
    return out


@pytest.mark.parametrize("area", CLEANED_AREAS)
def test_area_has_no_placeholder_docstrings(area: str) -> None:
    offenders = [hit for path in sorted((SRC / area).rglob("*.py")) for hit in scan(path)]
    assert not offenders, "placeholder docstrings:\n" + "\n".join(offenders[:20])


@pytest.mark.parametrize(
    ("name", "doc"),
    [
        ("forward", "forward.\n\n    Args:\n        x (torch.Tensor): Description."),
        ("__init__", "__init__."),
        ("forward", "Real text.\n\n    forward method for Block."),
        ("forward", "Executes PyTorch tensor operations."),
        ("forward", "x (torch.Tensor, shape (B, C) [inferred]): Expected input tensor."),
        ("forward", "Returns:\n        torch.Tensor: Output tensor."),
        ("forward", "Returns:\n        int: Description."),
        (
            "forward",
            "Supports Mixed Precision (AMP) and CUDA streams if configured in DataStagingService.",
        ),
    ],
)
def test_detector_flags_planted_placeholders(name: str, doc: str) -> None:
    assert placeholder_lines(name, doc)


@pytest.mark.parametrize(
    "doc",
    [
        "Apply the transform.\n\n    Args:\n        x: Image ``[B, C, H, W]``.",
        "Returns:\n        Output tensor of shape [N, C, H, W]",
        "num_heads (int): Attention heads.",
    ],
)
def test_detector_keeps_real_text(doc: str) -> None:
    assert not placeholder_lines("forward", doc)

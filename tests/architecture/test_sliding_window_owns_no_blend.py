"""``sliding_window.py`` stitches through spectramr_io and defines no blend of its own."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import spectramr.infrastructure.inference.sliding_window as sliding_window

from ._fitness_lib import forbidden_shapes, parse_file

_BLEND_NAMES = ("gaussian", "weight", "accumulate", "blend")
_CALLS = {"torch.exp", "torch.nn.functional.pad"}


def blend_violations(source: str | ast.Module) -> list[str]:
    """Each shape a second overlap blend takes: a window-weight helper, an in-place
    accumulation into a slice, a normalising division, or a hand-built pad."""
    tree = ast.parse(source) if isinstance(source, str) else source
    found = forbidden_shapes(tree, calls=_CALLS, call_attrs={"clamp"}, def_substrings=_BLEND_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
            found.append(f"accumulate into a slice at line {node.lineno}")
    return found


def test_sliding_window_defines_no_overlap_blend() -> None:
    assert blend_violations(parse_file(Path(sliding_window.__file__))) == []


@pytest.mark.parametrize(
    "planted",
    [
        "def create_gaussian_weight_3d(roi):\n    return roi\n",
        "async def accumulate(roi):\n    return roi\n",
        "def f(buf, w):\n    buf[:, :, 0:4] += w\n",
        "import torch\ndef f(x):\n    return torch.exp(x)\n",
        "import torch as t\ndef f(x):\n    return t.exp(x)\n",
        "from torch import exp\ndef f(x):\n    return exp(x)\n",
        "import torch.nn.functional as F\ndef f(x):\n    return F.pad(x, (0, 1))\n",
        "from torch.nn import functional\ndef f(x):\n    return functional.pad(x, (0, 1))\n",
        "from torch.nn.functional import pad\ndef f(x):\n    return pad(x, (0, 1))\n",
        "def f(a, c):\n    return a / c.clamp(min=1e-8)\n",
    ],
)
def test_a_planted_blend_turns_the_detector_red(planted: str) -> None:
    assert blend_violations(planted)

"""Power-iteration maps, calibrated maps and the map file readers are spectramr_io's."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import spectramr.infrastructure.physics.coil_sensitivity as coil_sensitivity

from ._fitness_lib import forbidden_shapes, parse_file

_CALLS = {
    "torch.nn.functional.conv2d",
    "torch.conv2d",
    "generator_from_seed",
    "safe_torch_load",
    "numpy.load",
    "nibabel.load",
}
_MODULES = {"nibabel", "spectramr.shared.utils.safe_io"}


def estimator_violations(source: str | ast.Module) -> list[str]:
    """Each shape a second power iteration or map reader takes: a box-filter convolution, a
    seeded start vector, a file read, or a ``*power_iter*`` def that loops."""
    tree = ast.parse(source) if isinstance(source, str) else source
    found = forbidden_shapes(tree, calls=_CALLS, modules=_MODULES)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and "power_iter" in node.name
            and any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(node))
        ):
            found.append(f"loop in def {node.name}")
    return found


def test_coil_sensitivity_defines_no_power_iteration_or_map_reader() -> None:
    assert estimator_violations(parse_file(Path(coil_sensitivity.__file__))) == []


@pytest.mark.parametrize(
    "planted",
    [
        "import torch.nn.functional as F\ndef f(x, k):\n    return F.conv2d(x, k)\n",
        "from torch.nn.functional import conv2d\ndef f(x, k):\n    return conv2d(x, k)\n",
        "import torch\ndef f(x, k):\n    return torch.conv2d(x, k)\n",
        "from x.rng import generator_from_seed\ndef f(s, d):\n    return generator_from_seed(s, d)\n",
        "from x.io import safe_torch_load\ndef f(p):\n    return safe_torch_load(p)\n",
        "import numpy as np\ndef f(p):\n    return np.load(p)\n",
        "import numpy\ndef f(p):\n    return numpy.load(p)\n",
        "from numpy import load\ndef f(p):\n    return load(p)\n",
        "import nibabel as nib\ndef f(p):\n    return nib.load(p)\n",
        "import nibabel\n",
        "from spectramr.shared.utils.safe_io import safe_torch_load\n",
        "def _power_iter(v):\n    for _ in range(3):\n        v = v\n    return v\n",
        "async def _power_iter(v):\n    for _ in range(3):\n        v = v\n    return v\n",
    ],
)
def test_a_planted_estimator_turns_the_detector_red(planted: str) -> None:
    assert estimator_violations(planted)

"""The scan noise-covariance fit and its store are spectramr_io's; spectramr defines no estimator."""

from __future__ import annotations

from pathlib import Path

import pytest

import spectramr.data.m4raw.noise_covariance_store as store
import spectramr.infrastructure.physics.coil_noise_fit as coil_noise_fit
import spectramr.infrastructure.physics.scan_coil_calibration as scan_coil_calibration

from ._fitness_lib import forbidden_shapes, parse_file

_SOLVERS = {"torch.linalg.solve", "torch.linalg.svdvals", "torch.linalg.eigh", "torch.einsum"}
_STORE_IO = {"json", "spectramr.shared.utils.safe_io"}


def estimator_violations(source) -> list[str]:
    """Each shape a second fit or store takes: a normal-equation solve, an estimator def,
    or the store's own JSON/lock/publish."""
    return forbidden_shapes(
        source, calls=_SOLVERS, modules=_STORE_IO, def_substrings=("covariance_from",)
    )


@pytest.mark.parametrize("module", [coil_noise_fit, scan_coil_calibration, store])
def test_the_module_defines_no_covariance_estimator(module) -> None:
    assert estimator_violations(parse_file(Path(module.__file__))) == []


@pytest.mark.parametrize(
    "planted",
    [
        "import torch\ndef f(n):\n    return torch.linalg.solve(n, n)\n",
        "import torch\ndef f(n):\n    return torch.linalg.svdvals(n)\n",
        "import torch.linalg as la\ndef f(n):\n    return la.eigh(n)\n",
        "from torch import linalg\ndef f(n):\n    return linalg.eigh(n)\n",
        "from torch.linalg import eigh\ndef f(n):\n    return eigh(n)\n",
        "import torch\ndef f(p):\n    return torch.einsum('nij,nkl->ikjl', p, p)\n",
        "import torch as t\ndef f(p):\n    return t.einsum('ij->ji', p)\n",
        "from torch import einsum\ndef f(p):\n    return einsum('ij->ji', p)\n",
        "from torch import einsum\n",
        "def estimate_covariance_from_nullspace(a):\n    return a\n",
        "async def estimate_covariance_from_nullspace(a):\n    return a\n",
        "import json\n",
        "from json import dumps\n",
        "from spectramr.shared.utils.safe_io import atomic_publish\n",
    ],
)
def test_a_planted_estimator_turns_the_detector_red(planted: str) -> None:
    assert estimator_violations(planted)

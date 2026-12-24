"""Every slice-capable registry axis is a spectramr_io call or a baselined torch kernel.

The per-family baselines under ``baselines/degradation_torch_slice_kernels/`` list the axes whose
2-D kernel is still torch; a family PR tags its kernels and deletes its lines (shrink-only with
``SPECTRAMR_UPDATE_ARCH_BASELINE=1``). Planted violations: ``tests/unit/architecture/``.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from typing import Any

import pytest
import torch

from . import _native_kernel_gate as gate
from ._fitness_lib import load_baseline, write_baseline
from ._name_ratchet import UPDATE_ENV

pytestmark = pytest.mark.architecture


def _baselines() -> dict[str, set[str]]:
    return {f: load_baseline(gate.baseline_name(f)) for f in gate.baseline_files()}


@pytest.fixture(scope="module")
def state():
    return gate.registry_state()


def test_every_slice_axis_is_tagged_or_baselined_exactly_once(state):
    axes, tags, declared = state
    if os.environ.get(UPDATE_ENV) == "1":
        torch_axes = {a for a in axes if tags[a] is None}
        for family, names in _baselines().items():
            write_baseline(gate.baseline_name(family), names & torch_axes, header=gate.HEADER)
    bad = gate.violations(axes, tags, declared, _baselines())
    assert not bad, "\n".join(bad)


def test_the_baselines_are_the_declared_families():
    assert set(gate.baseline_files()) <= set(gate.FAMILIES)  # a family file goes when it empties


def test_a_tagged_axis_fires_and_is_stamped(state):
    from scripts.ci.degradation_golden_inputs import required_kwargs
    from spectramr.infrastructure.physics.degradations import apply_degradation
    from spectramr.infrastructure.physics.degrade_seam import degrade_provenance

    _, tags, _ = state
    tagged = sorted(a for a, t in tags.items() if t)
    assert tagged
    x = torch.randn(1, 2, 16, 16, dtype=torch.complex64)
    for axis in tagged:
        needed: dict[str, Any] = required_kwargs(axis, x)
        apply_degradation(axis, x, 0.5, seed=3, **needed)
        assert degrade_provenance()[f"physics_registry/{axis}"]["backend"] == "cpu", axis


def test_a_cold_import_reaches_every_tag(state):
    _, tags, _ = state
    code = (
        "import json;"
        "import spectramr.infrastructure.physics.degradations as d;"
        "from spectramr.infrastructure.physics.degradations.native_call import "
        "declared_native_axes as n;"
        "print(json.dumps(sorted(n())))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == sorted(
        a for a, t in tags.items() if t
    )


def test_a_tagged_kernel_shares_its_volume_kernels_defaults(state):
    """While a volume realisation is still torch, a shared option has one default in both."""
    from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY
    from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
    from spectramr.infrastructure.physics.degradations.spec import Realisation, SliceKernel

    skip = {"x", "theta", "seed", "geometry", "voxel_mm", "kwargs", "kw"}
    drift = []
    for axis, tag in state[1].items():
        if not tag:
            continue
        spec = DEGRADATION_REGISTRY[axis]
        kernel = spec.implementations[AcquisitionMode.SLICE_2D]
        kernel = kernel.kernel if isinstance(kernel, SliceKernel) else kernel
        own = inspect.signature(kernel).parameters
        for mode in (AcquisitionMode.MULTISLICE_2D, AcquisitionMode.VOLUME_3D):
            if spec.realisation.get(mode) is not Realisation.NATIVE:
                continue
            try:
                theirs = inspect.signature(spec.implementations[mode]).parameters
            except (TypeError, ValueError):
                continue
            for name in (set(own) & set(theirs)) - skip:
                a, b = own[name].default, theirs[name].default
                if a is not inspect.Parameter.empty and b is not inspect.Parameter.empty and a != b:
                    drift.append(f"{axis}.{name} [{mode.value}]: slice {a!r} vs volume {b!r}")
    assert not drift, "\n".join(drift)

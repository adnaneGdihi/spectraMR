"""``BundleMultiEcho`` refusals on the plane: the scaled float64-compute echo and an unknown stage
option. Values (every sibling case, float64 compute, no siblings) and the TE-count and echo-shape
errors are pinned by ``project+[multi_echo]`` in ``_golden_det.py``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T
from tests.utils import nifti_fixture as nii


@pytest.fixture(autouse=True)
def _reset():
    yield
    configure_precision(PrecisionPlan())


def _write(path, shape, dtype, seed, scale=None, suffix=".nii"):
    g = np.random.default_rng(seed)
    x = (g.random(shape) * 300 - 100).astype(dtype)
    img = nii.Nifti1Image(x, np.diag([1.0, 1.5, 2.0, 1.0]))
    if scale is not None:
        img.header.set_slope_inter(*scale)
    out = path / f"sub-01_echo-{seed}_T2w{suffix}"
    nii.save(img, out)
    return str(out)


def _entries(paths, te=None, channels=1):
    e = {
        "input": (
            "scalar",
            torch.rand(channels, 4, 5, 3, generator=torch.Generator().manual_seed(0)),
        ),
        "sibling_echo_paths": list(paths) if paths is not None else None,
        "name": "s",
    }
    if te is not None:
        e["acquisition_metadata"] = {"TE": te}
    return e


def test_float64_compute_of_a_scaled_echo_is_refused_by_name(tmp_path):
    configure_precision(PrecisionPlan(mode="double"))
    paths = [_write(tmp_path, (6, 5, 4), np.int16, seed=1, scale=(2.0, 0.0))]
    with pytest.raises(ValueError, match="float64 compute of a scaled echo is not served"):
        P.BundleMultiEcho()(build(T, _entries(paths)))


def test_the_stage_refuses_an_unknown_option():
    from spectramr.data.plane._native import native
    from spectramr.data.plane.project.multi_echo import _STACK

    s = build(T, _entries(None))
    given = {"echoes": [], "compute": "float32", "te_len": None, "validate": True, "axis": 3}
    with pytest.raises(ValueError, match='has no option "axis"'):
        native.plane_stage_apply(_STACK, s, given)

"""``project+`` goldens of the routes whose bytes go through the in-crate correctly rounded
``hypot``/``hypotf``/``log1pf``/``log1p`` (``kernels::math::exact``) and that no other digest
reached: coil compression (``fix_phase`` divides each basis column by an f64 ``|z|``), the
complex128 arms of the magnitude stages and of the k-space log compression, and the elementwise
``log1p`` op in float32 and float64. Pinned on the plane only: no
owner run, as these pin the plane's own rounding. The coil-compression value was checked against a
binary128 ``hypot`` preloaded into the pre-#4928 wheel; a long-double ``hypot`` (one ``sqrtl``)
rounds twice and is not a valid reference on these eigh-heavy routes."""

from __future__ import annotations

import numpy as np
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._digest_project import _norm
from tests.unit.data.plane._golden_common import apply
from tests.unit.data.plane._golden_physics import nc_entries
from tests.unit.data.plane.project._parity import kspace_entries


def _c128(seed: int, shape=(2, 16, 12, 2)) -> dict:
    g = torch.Generator().manual_seed(seed)
    x = torch.complex(
        torch.rand(shape, generator=g, dtype=torch.float64),
        torch.rand(shape, generator=g, dtype=torch.float64) - 0.5,
    )
    return {"input": ("scalar", x), "target": ("scalar", x * 2), "file_id": f"scan_{seed}"}


def _compression() -> list:
    def wide(dtype) -> dict:
        e = kspace_entries(coils=6, seed=3)
        return {k: (v[0], v[1].to(dtype)) for k, v in e.items() if k in ("input", "target")}

    outs = []
    for solver in ("svd", "eigh"):
        for dtype in (torch.complex64, torch.complex128):
            stage = P.SVDCoilCompressionOnInput(num_virtual_coils=3, basis_solver=solver)
            outs += apply(stage, wide(dtype))
    return outs


def _non_cartesian_c128() -> list:
    N = P.NonCartesianSimulationTransform
    return [
        apply(N(pattern=p), nc_entries((2, 17, 21, 1), torch.complex128))
        for p in ("radial", "spiral")
    ]


def _log1p(dtype):
    def run() -> list:
        # Exact constructions only: numpy's geomspace/linspace round differently per SIMD level.
        k = np.arange(2001)
        mant = 1.0 + (k % 16) / 16.0
        near = np.arange(-999, 3001) / 1000.0
        x = np.concatenate(
            [near, np.ldexp(mant, k // 10 - 100), -np.ldexp(mant[:1001], k[:1001] // 10 - 102)]
        )
        src = x.astype(dtype)
        out = np.empty_like(src)
        native.unary_into(src, out, "log1p")
        return [out]

    return run


def _magnitude_c128() -> list:
    stages = [
        _norm("zscore"),
        _norm("minmax"),
        P.ForegroundMaskExtractor(),
        P.HomomorphicBiasFieldDecomposition(smoothness=1.5, kernel_size=5, image_key="input"),
    ]
    return [apply(s, _c128(k)) for s in stages for k in (0, 1)]


def _kspace_log_c128() -> list:
    return [apply(P.KSpaceNormalizationTransform(log_scaling=True), _c128(k)) for k in (0, 1)]


CASES = {
    "libm_coil_compression": _compression,
    "libm_non_cartesian_c128": _non_cartesian_c128,
    "libm_log1p_f32": _log1p(np.float32),
    "libm_log1p_f64": _log1p(np.float64),
    "libm_magnitude_c128": _magnitude_c128,
    "libm_kspace_log_c128": _kspace_log_c128,
}

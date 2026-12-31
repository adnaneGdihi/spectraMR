"""Parity helpers: one input built in the owner's backend and on the plane, and the comparison of
what each wrote (keys in order, image class, data bytes, affine, tensor entries, history)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from tests.unit.data.plane._frozen_twin import is_twin, twin, twin_input  # noqa: E402

owner_tio = twin(__name__, "spectramr.data.backend").tio

AFFINE = np.array([[1.0, 0, 0, 3], [0, 1.2, 0, -2], [0, 0, 2.0, 5], [0, 0, 0, 1]])


def _exact_gram(cov: torch.Tensor) -> torch.Tensor:
    """``cov @ cov.conj().T`` in float64 Python sums of a fixed order: a BLAS GEMM rounds
    differently on AVX2 and AVX-512 nodes, which would make every digest of this fixture
    depend on the node."""
    c = cov.to(torch.complex128).tolist()
    n = len(c)
    out = [
        [sum((c[i][k] * c[j][k].conjugate() for k in range(n)), 0j) for j in range(n)]
        for i in range(n)
    ]
    return torch.tensor(out, dtype=torch.complex128).to(cov.dtype)


def kspace_entries(coils: int = 4, seed: int = 0) -> dict:
    """A multicoil k-space subject's entries: complex input/target, interleaved kspace, maps,
    covariance, a non-coil mask."""
    g = torch.Generator().manual_seed(seed)

    def c(*shape):
        return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))

    maps = c(coils, 8, 6, 1)
    cov = c(coils, coils)
    return {
        "input": ("scalar", c(coils, 8, 6, 1)),
        "target": ("scalar", c(coils, 8, 6, 1)),
        "kspace": ("scalar", torch.randn(2 * coils, 8, 6, 1, generator=g)),
        "sensitivity_complex": ("scalar", maps),
        "sensitivity": ("scalar", maps.abs()),
        "mask": ("label", (torch.rand(1, 8, 6, 1, generator=g) > 0.5).float()),
        "noise_covariance": _exact_gram(cov),
        "name": "s0",
    }


def build(tio, entries: dict):
    """``entries`` as a subject of ``tio`` (every tensor cloned, so the two sides share nothing)."""
    if is_twin(tio):
        return twin_input(lambda: build(plane, entries))
    out = {}
    for k, v in entries.items():
        if isinstance(v, tuple):
            cls = tio.ScalarImage if v[0] == "scalar" else tio.LabelMap
            out[k] = cls(tensor=v[1].clone(), affine=AFFINE.copy())
        else:
            out[k] = v.clone() if isinstance(v, torch.Tensor) else v
    return tio.Subject(out)


def recorded(want, entries: dict, key: str) -> dict:
    """``entries`` with ``key``, which the owner passes through, as its tape holds it. A tensor drawn
    from the global generator equals the recorded one only in the recorded order of tests."""
    return {**entries, key: ("scalar", want[key].data)}


def history(out) -> list:
    return [(n, dict(args)) for n, args in out.applied_transforms]


def canonical_nan(t: torch.Tensor) -> torch.Tensor:
    """``t`` with every NaN as the canonical quiet NaN, which spectramr_io writes on every op
    (its ``fix(nan)`` series): a NaN's sign and payload are not part of the plane's contract."""
    if t.is_complex():
        return torch.view_as_complex(canonical_nan(torch.view_as_real(t)))
    if not t.is_floating_point():
        return t
    return torch.where(torch.isnan(t), torch.full_like(t, float("nan")), t)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return canonical_nan(t).contiguous().reshape(-1).view(torch.uint8)


def _same_tensor(a: torch.Tensor, b: torch.Tensor, key: str, atol: float) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (key, a.dtype, b.dtype, a.shape, b.shape)
    if atol == 0:
        assert torch.equal(_bytes(a), _bytes(b)), key
    else:
        assert torch.allclose(a, b, rtol=0, atol=atol, equal_nan=True), (key, (a - b).abs().max())


def _is_image(v) -> bool:
    return not isinstance(v, torch.Tensor) and hasattr(v, "affine") and hasattr(v, "data")


def assert_same(owner_out, plane_out, *, atol: dict | None = None, history: bool = True) -> None:
    """Keys in order, image classes, data and affines, tensor and other entries, history."""
    atol = atol or {}
    assert list(owner_out.keys()) == list(plane_out.keys())
    for key, a in owner_out.items():
        b = plane_out[key]
        if _is_image(a):
            assert type(a).__name__ == type(b).__name__, key
            _same_tensor(a.data, b.data, key, atol.get(key, 0))
            assert np.array_equal(np.asarray(a.affine), np.asarray(b.affine)), key
        elif isinstance(a, torch.Tensor):
            _same_tensor(a, b, key, atol.get(key, 0))
        else:
            assert a == b, key
    if history:
        names = [(n, dict(args)) for n, args in owner_out.applied_transforms]
        assert names == [(n, dict(args)) for n, args in plane_out.applied_transforms]

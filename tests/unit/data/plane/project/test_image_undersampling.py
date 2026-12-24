"""``RetrospectiveImageUndersampling`` against ``data/transforms/image_undersampling.py``: the
aliased input given the owner's mask for every ``MaskType`` (FFT at float32 rounding), the
native mask of the types that draw nothing equal to the owner's, the fixed per-shape mask of the
random types (same ACS band and budget, line frequencies equal in distribution), pass-through,
refusals and history."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.core.native_extension import extension_submodule
from spectramr.data.plane._native import native
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.sampling import MaskGenerator, MaskType
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.image_undersampling")
masks = extension_submodule("the k-space mask families", "masks")


def _entries(shape=(1, 32, 24, 2), seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "input": ("scalar", torch.rand(*shape, generator=g)),
        "target": ("scalar", torch.rand(*shape, generator=g)),
    }


def _owner_mask(h, w, r, cf, kind=MaskType.CARTESIAN_LINES, seed=None):
    m = MaskGenerator(seed).generate_mask(kind, (h, w), acceleration_factor=r, center_fraction=cf)
    return torch.as_tensor(m).reshape(h, w).float()


def _owner_rows(h, w, r, cf, seed=None):
    return _owner_mask(h, w, r, cf, seed=seed)[:, 0].nonzero().flatten()


def _replay(mask) -> dict:
    return {"RetrospectiveImageUndersampling": {"mask": mask}}


def _compare(kind, r, cf, inject, entries=None):
    entries = entries or _entries()
    port = P.RetrospectiveImageUndersampling(acceleration=r, center_fraction=cf, mask_type=kind)
    o = owner.RetrospectiveImageUndersampling(acceleration=r, center_fraction=cf, mask_type=kind)
    want = o(build(owner_tio, entries))
    # The mask the owner used (sle_kappa draws from torch's global generator).
    mask = torch.as_tensor(o._mask_cache[(32, 24)]).float() if inject else None
    got = native.plane_stage_apply(port, build(T, entries), None, _replay(mask) if inject else {})
    want.applied_transforms.clear()
    tol = 1e-12 if entries["input"][1].dtype == torch.float64 else 2e-6
    assert_same(want, got, atol={"input": tol}, history=False)


@pytest.mark.parametrize("kind", [m.value for m in MaskType])
@pytest.mark.parametrize("r, cf", [(4.0, 0.08), (2.0, 0.2), (8.0, 0.1), (1.5, 0.5)])
def test_given_the_owners_mask_the_input_is_the_owners(kind, r, cf):
    _compare(kind, r, cf, inject=True)


@pytest.mark.parametrize("kind", ["equispaced", "cartesian_peripheral", "radial", "spiral"])
@pytest.mark.parametrize("r, cf", [(4.0, 0.08), (2.0, 0.2), (3.0, 0.1)])
def test_a_mask_without_draws_is_the_owners_natively(kind, r, cf):
    _compare(kind, r, cf, inject=False)


def test_a_float64_image_is_the_masked_transform_given_its_lines():
    # Computed here, not replayed: the frozen owner drew its lines from the retired NumPy stream.
    entries = {k: (kind, x.double()) for k, (kind, x) in _entries().items()}
    port = P.RetrospectiveImageUndersampling(acceleration=4.0)
    mask = _owner_mask(32, 24, 4.0, 0.08)
    got = native.plane_stage_apply(port, build(T, entries), None, _replay(mask))
    kspace = fft2c(entries["input"][1].permute(3, 0, 1, 2).contiguous())
    want = ifft2c(kspace * mask).abs().permute(1, 2, 3, 0)
    assert got["input"].data.dtype == torch.float64
    torch.testing.assert_close(got["input"].data, want, rtol=0, atol=1e-12)
    assert torch.equal(got["target"].data, entries["target"][1])


def test_the_native_mask_is_fixed_per_shape_with_the_owners_band_and_budget():
    entries = _entries()
    port = P.RetrospectiveImageUndersampling(acceleration=4.0)
    with T.draw_scope("a", seed=1):
        a = port(build(T, entries))
    with T.draw_scope("b", seed=2):
        b = port(build(T, entries))
    assert torch.equal(a["input"].data, b["input"].data)
    line = np.zeros(32, dtype=np.uint8)
    params = {"acceleration": 4.0, "center_fraction": 0.08, "decay_power": 2.0}
    assert masks.line_mask_into("cartesian", params, line, seed=42) == len(
        _owner_rows(32, 24, 4.0, 0.08)
    )
    mask = torch.from_numpy(line).float()[:, None].expand(32, 24)
    given = native.plane_stage_apply(port, build(T, entries), None, _replay(mask))
    assert torch.equal(given["input"].data, a["input"].data)


def test_line_frequencies_match_the_owners_in_distribution():
    n, runs = 64, 300
    params = {"acceleration": 4.0, "center_fraction": 0.08, "decay_power": 2.0}
    native_freq, owner_freq = np.zeros(n), np.zeros(n)
    for s in range(runs):
        line = np.zeros(n, dtype=np.uint8)
        masks.line_mask_into("cartesian", params, line, seed=1000 + s)
        native_freq += line
        owner_freq[_owner_rows(n, 8, 4.0, 0.08, seed=s).numpy()] += 1
    assert np.abs(native_freq - owner_freq).max() / runs < 0.15


def test_acceleration_one_passes_through_and_history_is_the_owners():
    entries = _entries()
    want = owner.RetrospectiveImageUndersampling(acceleration=1.0)(build(owner_tio, entries))
    got = P.RetrospectiveImageUndersampling(acceleration=1.0)(build(T, entries))
    assert_same(want, got)


def test_errors_are_the_owners():
    for kw in ({"acceleration": 0.5}, {"center_fraction": 0.0}, {"center_fraction": 1.5}):
        with pytest.raises(ValueError) as want:
            owner.RetrospectiveImageUndersampling(**kw)
        with pytest.raises(ValueError) as got:
            P.RetrospectiveImageUndersampling(**kw)
        assert str(got.value) == str(want.value)
    entries = {"target": _entries()["target"]}
    with pytest.raises(KeyError) as want:
        owner.RetrospectiveImageUndersampling()(build(owner_tio, entries))
    with pytest.raises(KeyError) as got:
        P.RetrospectiveImageUndersampling()(build(T, entries))
    assert str(got.value) == str(want.value)


def test_a_misspelt_option_is_refused_by_name():
    good = {
        "acceleration": 4.0,
        "center_fraction": 0.08,
        "mask_type": "radial",
        "image_key": "input",
        "target_key": "target",
    }
    native.plane_project_check("RetrospectiveImageUndersampling", good)
    with pytest.raises(ValueError, match='has no option "center_fractoin"'):
        native.plane_project_check(
            "RetrospectiveImageUndersampling", {**good, "center_fractoin": 0.1}
        )


def test_a_higher_acceleration_removes_more_energy():
    base = torch.rand(1, 32, 32, 1, generator=torch.Generator().manual_seed(0))
    deviation = {}
    for r in (2.0, 8.0):
        out = P.RetrospectiveImageUndersampling(acceleration=r)(
            build(T, {"input": ("scalar", base.clone())})
        )
        deviation[r] = float((out["input"].data - base).abs().mean())
    assert deviation[8.0] > deviation[2.0]

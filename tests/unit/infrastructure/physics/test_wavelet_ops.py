"""The orthonormal wavelet Psi of the CS baseline, and the exact complex soft threshold."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.wavelet_ops import (
    WAVELET_FILTERS,
    OrthogonalWavelet2D,
    complex_soft_threshold,
)


@pytest.mark.parametrize("name", sorted(WAVELET_FILTERS))
@pytest.mark.parametrize("levels", [1, 2])
def test_perfect_reconstruction_on_complex_images(name: str, levels: int) -> None:
    torch.manual_seed(0)
    psi = OrthogonalWavelet2D(name, levels)
    x = torch.randn(2, 1, 32, 32, dtype=torch.complex128)
    coeffs = psi.forward(x)
    assert coeffs.shape == x.shape and coeffs.is_complex()
    torch.testing.assert_close(psi.inverse(coeffs), x, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", sorted(WAVELET_FILTERS))
def test_transform_matrix_is_orthonormal(name: str) -> None:
    """Psi Psi^T = I on 16x16, built column by column: Parseval, not only invertibility."""
    psi = OrthogonalWavelet2D(name, 1)
    basis = torch.eye(256, dtype=torch.float64).reshape(256, 16, 16)
    matrix = psi.forward(basis).reshape(256, 256)
    torch.testing.assert_close(matrix @ matrix.T, torch.eye(256, dtype=torch.float64))


@pytest.mark.parametrize("name", sorted(WAVELET_FILTERS))
def test_matches_pywt_periodization(name: str) -> None:
    """The names mean what pywt means by them, coefficient for coefficient."""
    pywt = pytest.importorskip("pywt")
    x = torch.randn(32, 32, dtype=torch.float64)
    ours = OrthogonalWavelet2D(name, 2).forward(x).numpy()
    reference = pywt.wavedec2(x.numpy(), name, mode="periodization", level=2)
    array, _ = pywt.coeffs_to_array(reference)
    assert abs(ours - array).max() < 1e-12


def test_detail_mask_excludes_only_the_coarsest_approximation() -> None:
    mask = OrthogonalWavelet2D("haar", 2).detail_mask(32, 32)
    assert not mask[:8, :8].any() and mask.sum() == 32 * 32 - 64


def test_unknown_wavelet_and_bad_levels_raise() -> None:
    with pytest.raises(ValueError, match="Unknown wavelet 'sym8'"):
        OrthogonalWavelet2D("sym8", 2)
    for levels in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="positive integer"):
            OrthogonalWavelet2D("haar", levels)  # type: ignore[arg-type]


def test_shape_the_levels_cannot_divide_raises() -> None:
    with pytest.raises(ValueError, match="divisible by 8"):
        OrthogonalWavelet2D("haar", 3).forward(torch.zeros(1, 1, 20, 32))
    with pytest.raises(ValueError, match="at least 8 samples"):
        OrthogonalWavelet2D("db4", 4).forward(torch.zeros(1, 1, 32, 32))


def test_complex_soft_threshold_is_the_exact_l1_prox() -> None:
    """Magnitude shrinks by tau, phase kept, |z| <= tau is exactly zero."""
    z = torch.tensor([3 + 4j, 0.3 + 0.4j, 0j, -2 + 0j], dtype=torch.complex128)
    out = complex_soft_threshold(z, 1.0)
    expected = torch.tensor([3 * 0.8 + 4j * 0.8, 0, 0, -1 + 0j], dtype=torch.complex128)
    torch.testing.assert_close(out, expected)
    # Optimality: no perturbation lowers 0.5|p - z|^2 + tau |p|.
    torch.manual_seed(1)
    z = torch.randn(64, dtype=torch.complex128)
    p = complex_soft_threshold(z, 0.5)

    def cost(v: torch.Tensor) -> torch.Tensor:
        return 0.5 * (v - z).abs().pow(2).sum() + 0.5 * v.abs().sum()

    for _ in range(20):
        delta = 1e-3 * torch.randn(64, dtype=torch.complex128)
        assert cost(p) <= cost(p + delta) + 1e-12


def test_single_axis_haar_is_the_pairwise_sum_and_difference() -> None:
    psi = OrthogonalWavelet2D("haar", 1)
    x = torch.tensor([[1.0, 3.0, 2.0, 6.0]], dtype=torch.float64)
    c = psi.analyse_axis(x, -1)
    r = 2.0**0.5
    torch.testing.assert_close(c, torch.tensor([[4 / r, 8 / r, -2 / r, -4 / r]], dtype=torch.float64))
    torch.testing.assert_close(psi.synthesise_axis(c, -1), x)
    with pytest.raises(ValueError, match="odd length"):
        psi.analyse_axis(torch.zeros(3), -1)
    with pytest.raises(ValueError, match="odd length"):
        psi.synthesise_axis(torch.zeros(3), -1)


def test_the_device_constants_are_built_once() -> None:
    """The CPU-lane half of the sync guard: a second call reuses the first call's tensors."""
    psi = OrthogonalWavelet2D("db4", 2)
    x = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
    assert all(a is b for a, b in zip(psi._filters(x), psi._filters(x), strict=True))
    assert psi._taps(32, 8, x.device) is psi._taps(32, 8, x.device)
    assert psi.detail_mask(32, 32) is psi.detail_mask(32, 32, device=x.device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync debug mode needs CUDA")
def test_the_transform_copies_nothing_to_the_device_per_call() -> None:
    """Forward, inverse and the detail mask run with no host sync."""
    psi = OrthogonalWavelet2D("db4", 2)
    x = torch.randn(2, 1, 32, 32, dtype=torch.complex64, device="cuda")
    psi.inverse(psi.forward(x))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = psi.inverse(psi.forward(x))
        psi.detail_mask(32, 32, device=x.device)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(out, x, atol=1e-5, rtol=0)


def _gather_reference(psi: OrthogonalWavelet2D, x: torch.Tensor, inverse: bool) -> torch.Tensor:
    """The per-axis filter path the GEMM levels replaced, kept as the definition."""
    h, w = x.shape[-2:]
    out = x.clone()
    for level in (reversed(range(psi.levels)) if inverse else range(psi.levels)):
        hh, ww = h >> level, w >> level
        band = out[..., :hh, :ww]
        if inverse:
            band = psi.synthesise_axis(psi.synthesise_axis(band, -2), -1)
        else:
            band = psi.analyse_axis(psi.analyse_axis(band, -1), -2)
        out = out.clone()
        out[..., :hh, :ww] = band
    return out


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_the_gemm_levels_equal_the_filter_path_on_a_rectangular_image(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    psi = OrthogonalWavelet2D("db4", 3)
    x = torch.randn(2, 1, 80, 48, dtype=dtype)
    coeffs = psi.forward(x)
    assert coeffs.dtype == dtype
    torch.testing.assert_close(coeffs, _gather_reference(psi, x, inverse=False), rtol=0, atol=1e-12)
    torch.testing.assert_close(psi.inverse(coeffs), _gather_reference(psi, coeffs, inverse=True), rtol=0, atol=1e-12)


@pytest.mark.parametrize(("name", "levels"), [("db4", 1), ("db4", 2), ("haar", 3)])
def test_gradients_flow_through_both_directions(name: str, levels: int) -> None:
    """LISTA trains through Psi; from level 2 on, each level reads the slice the last one wrote."""
    psi = OrthogonalWavelet2D(name, levels)
    x = torch.randn(1, 1, 16, 16, dtype=torch.complex128, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: psi.inverse(psi.forward(v) * 2.0), (x,))


def test_the_matmuls_run_without_tf32_or_autocast_and_restore_the_flag(monkeypatch) -> None:
    """TF32 (on by default on Ada) would round Psi far from orthonormal; no CPU result shows it."""
    matmul = torch.backends.cuda.matmul
    saved = matmul.allow_tf32
    matmul.allow_tf32 = True
    try:
        psi = OrthogonalWavelet2D("db4", 2)
        seen: list[bool] = []
        build = psi.matrix

        def spy(*args, **kwargs):
            seen.append(matmul.allow_tf32)
            return build(*args, **kwargs)

        monkeypatch.setattr(psi, "matrix", spy)
        x = torch.randn(1, 1, 32, 32, dtype=torch.complex64)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            coeffs = psi.forward(x)
        assert seen and not any(seen)
        assert matmul.allow_tf32 is True
        assert coeffs.dtype == torch.complex64
        torch.testing.assert_close(psi.inverse(coeffs), x, rtol=0, atol=1e-5)
    finally:
        matmul.allow_tf32 = saved

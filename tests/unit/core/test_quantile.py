"""Tests for the shared robust-quantile helper (data-layer audit D2).

``torch.quantile`` raises once the reduced dimension exceeds 2**24 elements.
Three copies of a decimating workaround had accumulated; the data layer had
none at all, and its five raw calls sit on the robust-scale path that decides
what intensity the model sees.
"""

from __future__ import annotations

import functools

import pytest
import spectramr_io
import torch

from spectramr.core.quantile import QUANTILE_MAX_ELEMS, robust_quantile


@functools.cache
def _torch_caps_quantile() -> bool:
    """torch <= 2.13 raises above 2**24 elements; 2.14 lifts the cap to 2**53 on CPU."""
    try:
        torch.quantile(torch.zeros(QUANTILE_MAX_ELEMS + 1), 0.5)
    except RuntimeError:
        return True
    return False


class TestBelowTheCapItIsATransparentDelegate:
    """The guard must not perturb any number it was not needed for."""

    @pytest.mark.parametrize("q", [0.0, 0.5, 0.9, 0.99, 1.0])
    def test_flat_matches_torch_exactly(self, q: float) -> None:
        torch.manual_seed(0)
        x = torch.rand(10_000)
        assert torch.equal(robust_quantile(x, q), torch.quantile(x, q))

    def test_dim_matches_torch_exactly(self) -> None:
        torch.manual_seed(0)
        x = torch.rand(16, 512)
        assert torch.equal(robust_quantile(x, 0.75, dim=1), torch.quantile(x, 0.75, dim=1))


class TestAboveTheCapItDecimatesInsteadOfRaising:
    """Exercised with a small ``max_elems`` — allocating 2**24 floats per test
    would be 64 MB and slow, and the branch is the same one."""

    def test_flat_path_survives(self) -> None:
        x = torch.arange(10_000, dtype=torch.float32)
        # The library's own error is what this helper is here to avoid, where torch has it.
        if _torch_caps_quantile():
            with pytest.raises(RuntimeError):
                torch.quantile(torch.empty(QUANTILE_MAX_ELEMS + 1), 0.5)
        out = robust_quantile(x, 0.5, max_elems=100)
        assert out.isfinite()

    def test_dim_path_survives(self) -> None:
        x = torch.arange(4 * 10_000, dtype=torch.float32).reshape(4, 10_000)
        out = robust_quantile(x, 0.5, dim=1, max_elems=100)
        assert out.shape == (4,)
        assert out.isfinite().all()

    def test_the_decimated_answer_stays_close(self) -> None:
        """Uniform subsampling leaves these quantiles statistically unchanged —
        the assumption the decimation rests on, so it is asserted rather than
        trusted.

        Tested at a 10x decimation. In production the ratio is far gentler: the
        stride is ``ceil(n / 2**24)``, so a tensor must exceed ~33.5M elements
        before even 2x kicks in, and the surviving sample count never drops
        below 16.7M. A 100x decimation (500 surviving samples) has a median
        standard error of ~0.022 and fails a 0.02 tolerance on sampling noise
        alone — which says something about the test, not the helper.
        """
        torch.manual_seed(0)
        x = torch.rand(50_000)
        for q in (0.5, 0.9, 0.99):
            exact = torch.quantile(x, q)
            approx = robust_quantile(x, q, max_elems=5_000)
            assert torch.allclose(exact, approx, atol=0.02), f"q={q}"

    def test_decimation_is_deterministic(self) -> None:
        """An even stride, never ``randperm``: a random draw here would perturb
        ``initialize_accelerator`` seeding and break reproducibility."""
        torch.manual_seed(0)
        x = torch.rand(50_000)
        first = robust_quantile(x, 0.9, max_elems=500)
        for _ in range(3):
            assert torch.equal(robust_quantile(x, 0.9, max_elems=500), first)


class TestTheDuplicatesDelegate:
    """One implementation, not three (#5: `data/` cannot import `infrastructure/`)."""

    def test_the_normalization_ssot_has_no_raw_quantile_calls_left(self) -> None:
        """The five data-layer sites were the unguarded ones."""
        import inspect

        from spectramr.data.normalization import image_math, kspace_scale
        from spectramr.data.plane.project import normalization

        source = "".join(inspect.getsource(m) for m in (normalization, image_math, kspace_scale))
        assert "torch.quantile(" not in source, (
            "a raw torch.quantile reappeared in the normalization SSOT; route "
            "it through spectramr.core.quantile.robust_quantile"
        )


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, ...]]:
    calls: list[tuple[float, ...]] = []
    real = spectramr_io.percentile

    def spy(x, percentiles):
        calls.append(tuple(percentiles))
        return real(x, percentiles)

    monkeypatch.setattr(spectramr_io, "percentile", spy)
    return calls


def _assert_last_bit(got: torch.Tensor, want: torch.Tensor) -> None:
    """The library interpolates in float64 and rounds once; torch interpolates in the dtype."""
    assert got.dtype == want.dtype and got.shape == want.shape
    ulp = torch.nextafter(want.abs(), torch.full_like(want, float("inf"))) - want.abs()
    assert bool(((got - want).abs() <= ulp).all())


class TestTheLibraryServesGraphFreeTensors:
    @pytest.mark.parametrize("n", [1, 7, 4097, 409_600])
    @pytest.mark.parametrize("q", [0.0, 0.33, 0.5, 0.99, 0.995, 1.0])
    def test_float32_is_within_one_ulp_of_torch(
        self, n: int, q: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _spy(monkeypatch)
        x = torch.randn(n, generator=torch.Generator().manual_seed(n)).abs()
        _assert_last_bit(robust_quantile(x, q), torch.quantile(x, q))
        assert len(calls) == 1

    def test_float64_is_within_the_interpolation_rounding(self) -> None:
        x = torch.randn(102_400, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        for q in (0.05, 0.5, 0.99):
            torch.testing.assert_close(
                robust_quantile(x, q), torch.quantile(x, q), rtol=1e-12, atol=1e-15
            )

    @pytest.mark.parametrize("n", [7, 4097, 409_600])
    def test_several_quantiles_are_one_library_call(
        self, n: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _spy(monkeypatch)
        x = torch.randn(n, generator=torch.Generator().manual_seed(n))
        q = torch.linspace(0.0, 1.0, 256)
        _assert_last_bit(robust_quantile(x, q.tolist()), torch.quantile(x, q))
        assert len(calls) == 1

    def test_several_quantiles_of_a_graph_keep_their_gradient(self) -> None:
        x = torch.arange(10.0, requires_grad=True)
        out = robust_quantile(x, (0.0, 1.0))
        out.sum().backward()
        assert out.shape == (2,) and x.grad is not None and x.grad.sum() == 2.0

    def test_several_quantiles_along_a_dim_match_torch(self) -> None:
        x = torch.randn(4, 101, generator=torch.Generator().manual_seed(0))
        want = torch.quantile(x, torch.tensor((0.25, 0.75)), dim=1)
        assert robust_quantile(x, (0.25, 0.75), dim=1).equal(want)

    def test_one_out_of_range_quantile_of_several_raises(self) -> None:
        with pytest.raises(RuntimeError):
            robust_quantile(torch.rand(8), (0.5, 1.5))

    def test_a_graph_stays_on_torch_and_keeps_its_gradient(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _spy(monkeypatch)
        x = torch.arange(10.0, requires_grad=True)
        robust_quantile(x, 0.5).backward()
        assert not calls and x.grad is not None and x.grad.sum() == 1.0

    def test_no_grad_on_a_leaf_that_requires_grad_is_served(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _spy(monkeypatch)
        with torch.no_grad():
            robust_quantile(torch.arange(10.0, requires_grad=True), 0.5)
        assert len(calls) == 1

    def test_nan_propagates(self) -> None:
        assert robust_quantile(torch.tensor([1.0, float("nan"), 2.0]), 0.5).isnan()

    def test_an_infinite_neighbour_reads_as_nan_like_numpy(self) -> None:
        """Deliberate: torch answers 2.0 here. A host check would sync on CUDA."""
        assert robust_quantile(torch.tensor([1.0, 2.0, float("inf")]), 0.5).isnan()

    def test_other_dtypes_still_raise_through_torch(self) -> None:
        with pytest.raises(RuntimeError):
            robust_quantile(torch.zeros(8, dtype=torch.float16), 0.5)

    @pytest.mark.parametrize("q", [-0.1, 1.5])
    def test_out_of_range_q_raises(self, q: float) -> None:
        with pytest.raises((RuntimeError, ValueError)):
            robust_quantile(torch.rand(8), q)

    def test_the_decimated_survivors_are_what_gets_ranked(self) -> None:
        x = torch.rand(60_000, generator=torch.Generator().manual_seed(0))
        assert robust_quantile(x, 0.9, max_elems=20_000).equal(torch.quantile(x[::3], 0.9))


# Module level: the gpu auto-mark reads a test's class source, and would take the CPU tests along.
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_matches_torch_without_a_host_sync() -> None:
    x = torch.rand(409_600, device="cuda")
    want = torch.quantile(x, 0.99)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = robust_quantile(x, 0.99)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert got.device == x.device
    _assert_last_bit(got, want)
    many = robust_quantile(x, (0.5, 0.95))
    assert many.device == x.device
    _assert_last_bit(many, torch.quantile(x, many.new_tensor((0.5, 0.95))))


@pytest.mark.slow
def test_survives_the_real_torch_cap() -> None:
    """A flatten just over 2**24 elements makes bare ``torch.quantile`` raise; the wrapper must not."""
    x = torch.rand(QUANTILE_MAX_ELEMS + 1024)
    try:
        torch.quantile(x, 0.75)
    except RuntimeError as exc:
        assert "too large" in str(exc)
    out = robust_quantile(x, 0.75)
    assert torch.isfinite(out).all()
    assert 0.0 <= float(out) <= 1.0

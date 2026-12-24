"""The domain views and the lift that merges them on one grid.

A k-space bin and an image pixel at the same index are unrelated locations, so
adding a k-space feature map to an image feature map index by index mixes two
coordinate systems. Each lift test below plants that shape.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.attention_domains import (
    complex_to_interleaved,
    interleaved_to_complex,
)
from spectramr.models.generators.diffusion_transformer_views import (
    CrossDomainLift,
    both_domain_views,
)

SIZE = 32
CHANNELS = 8


# ---------------------------------------------------------------------------
# both_domain_views: the transform is the whole point
# ---------------------------------------------------------------------------


def test_the_declared_domain_view_is_returned_untouched() -> None:
    """The view that already IS the input must not be round-tripped through FFT.

    An implementation that transformed both would accumulate ``ifft2c(fft2c(x))``
    error on the branch that needed nothing done to it.
    """
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    k_view, _ = both_domain_views(x, "kspace")
    assert k_view is x
    _, image_native = both_domain_views(x, "image")
    assert image_native is x


def test_the_derived_view_is_the_real_transform() -> None:
    """The second view is ``ifft2c``/``fft2c`` of the first, not a copy."""
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    _, i_view = both_domain_views(x, "kspace")
    expected = complex_to_interleaved(ifft2c(interleaved_to_complex(x)))
    assert torch.allclose(i_view, expected, atol=1e-6)

    k_view, _ = both_domain_views(x, "image")
    expected_k = complex_to_interleaved(fft2c(interleaved_to_complex(x)))
    assert torch.allclose(k_view, expected_k, atol=1e-6)


def test_the_two_domains_do_not_produce_the_same_pair() -> None:
    """The planted facade: a stem that ignored the domain would tie here."""
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    as_kspace = both_domain_views(x, "kspace")
    as_image = both_domain_views(x, "image")
    assert not torch.allclose(as_kspace[0], as_image[0], atol=1e-4)
    assert not torch.allclose(as_kspace[1], as_image[1], atol=1e-4)


# ---------------------------------------------------------------------------
# log-compressed k-space: the image view is the image of the linear spectrum
# ---------------------------------------------------------------------------


def _compressed_kspace(coils: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    linear = torch.randn(2, coils, SIZE, SIZE, dtype=torch.complex64) * 3.0
    return compress_kspace_log(linear), linear


def test_a_log_scaled_image_view_is_the_ifft_of_the_decompressed_spectrum() -> None:
    """PLANTED: the old view, ifft2c of log1p(|k|)·phase, is not the image."""
    from spectramr.data.normalization.kspace_log import decompress_kspace_log

    k_log, _ = _compressed_kspace()
    x = complex_to_interleaved(k_log)
    _, i_view = both_domain_views(x, "kspace", log_scaled_channels=CHANNELS)
    expected = complex_to_interleaved(ifft2c(decompress_kspace_log(k_log)))
    assert torch.allclose(i_view, expected, atol=1e-5)
    _, old_view = both_domain_views(x, "kspace")
    assert not torch.allclose(i_view, old_view, atol=1e-3)


def test_trailing_smap_channels_are_not_decompressed() -> None:
    k_log, _ = _compressed_kspace(coils=4)
    smap_spectra = torch.randn(2, 2, SIZE, SIZE, dtype=torch.complex64)
    x = complex_to_interleaved(torch.cat([k_log, smap_spectra], dim=1))
    _, i_view = both_domain_views(x, "kspace", log_scaled_channels=CHANNELS)
    tail = interleaved_to_complex(i_view)[:, 4:]
    assert torch.allclose(tail, ifft2c(smap_spectra), atol=1e-5)


def test_an_image_domain_field_ignores_log_scaled_channels() -> None:
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    assert both_domain_views(x, "image", log_scaled_channels=CHANNELS)[1] is x


# ---------------------------------------------------------------------------
# CrossDomainLift: the other view is transformed back before the merge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("domain", "to_other", "back"), [("kspace", ifft2c, fft2c), ("image", fft2c, ifft2c)]
)
def test_the_other_view_is_filtered_then_transformed_back(domain, to_other, back) -> None:
    lift = CrossDomainLift(CHANNELS, domain)
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    other = complex_to_interleaved(to_other(interleaved_to_complex(x)))
    expected = complex_to_interleaved(back(interleaved_to_complex(lift.other(other))))
    out = lift(x)
    assert torch.equal(out[:, :CHANNELS], x)
    assert torch.allclose(out[:, CHANNELS:], expected, atol=1e-5)


def test_the_other_view_is_not_left_on_its_own_grid() -> None:
    """PLANTED: the old stem summed the other view's features at its own indices."""
    lift = CrossDomainLift(CHANNELS, "kspace")
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    image_view = complex_to_interleaved(ifft2c(interleaved_to_complex(x)))
    misaligned = lift.other(image_view)
    assert not torch.allclose(lift(x)[:, CHANNELS:], misaligned, atol=1e-3)


def test_an_identity_filter_returns_every_bin_to_its_own_index() -> None:
    """With the image-side filter set to identity, the mapped view is the input itself."""
    lift = CrossDomainLift(CHANNELS, "kspace")
    with torch.no_grad():
        for i in (0, 2):
            conv = lift.other[i]
            conv.weight.zero_(), conv.bias.zero_()
            conv.weight[:, :, 1, 1] = torch.eye(CHANNELS)
    lift.other[1] = torch.nn.Identity()
    x = torch.randn(2, CHANNELS, SIZE, SIZE)
    assert torch.allclose(lift(x)[:, CHANNELS:], x, atol=1e-5)


def test_geometry_channels_pass_through_and_never_enter_the_transform() -> None:
    lift = CrossDomainLift(CHANNELS + 4, "kspace", geometry_channels=4)
    x = torch.randn(2, CHANNELS + 4, SIZE, SIZE)
    y = x.clone()
    y[:, CHANNELS:] = torch.randn(2, 4, SIZE, SIZE)
    out_x, out_y = lift(x), lift(y)
    assert out_x.shape[1] == lift.out_channels == 2 * CHANNELS + 4
    assert torch.equal(out_x[:, -4:], x[:, CHANNELS:])
    assert torch.equal(out_x[:, : 2 * CHANNELS], out_y[:, : 2 * CHANNELS])


@pytest.mark.parametrize(("channels", "geometry"), [(7, 0), (8, 3), (4, 4)])
def test_an_impossible_channel_split_raises(channels: int, geometry: int) -> None:
    with pytest.raises(ValueError, match="even"):
        CrossDomainLift(channels, "kspace", geometry_channels=geometry)


def test_an_unknown_domain_raises() -> None:
    with pytest.raises(ValueError, match="feature_domain"):
        CrossDomainLift(CHANNELS, "frequency-ish")


@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_the_lift_transforms_in_float32_under_reduced_precision_autocast(domain: str) -> None:
    lift = CrossDomainLift(CHANNELS, domain)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = lift(torch.randn(2, CHANNELS, 8, 8))
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

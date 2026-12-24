"""P14: coil root-sum-of-squares at four inline sites against the owner ``coil_combine_rss``.

The owner adds ``eps=1e-8`` inside the root. Three sites add nothing; ``kspace_image_domain_scale``
adds ``eps`` for more than one coil only. Each site is driven on the same image through
``fft2c``; a merge must change exactly the numbers asserted as differing.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.m4raw.coil_map_quality as quality
from spectramr.data.adapters.channels import RSSCoilsToMagnitude
from spectramr.data.m4raw_noise_units import noise_unit_rss
from spectramr.data.normalization.kspace_scale import kspace_image_domain_scale
from spectramr.infrastructure.physics.fft_ops import coil_combine_rss, fft2c

_EPS = 1e-8


def _image(value: float, coils: int = 2, size: int = 4) -> torch.Tensor:
    """``(1, C, H, W)`` complex image with every pixel equal to ``value``."""
    return torch.full((1, coils, size, size), value, dtype=torch.complex64)


def _site_values(image: torch.Tensor) -> dict[str, float]:
    """The first pixel of each site's RSS of ``image``, every site fed the same object."""
    kspace = fft2c(image)
    seen: dict[str, torch.Tensor] = {}
    original = quality.body_mask

    def spy(rss: torch.Tensor) -> torch.Tensor:
        seen["rss"] = rss.clone()
        return original(rss)

    quality.body_mask = spy
    try:
        slices = kspace
        quality.map_hole_fraction(torch.ones(1, *image.shape[-2:]), slices, 0.5)
    finally:
        quality.body_mask = original
    return {
        "owner": coil_combine_rss(image).flatten()[0].item(),
        "m4raw_noise_units.noise_unit_rss": noise_unit_rss(kspace[0], 1.0).flatten()[0].item(),
        "adapters.RSSCoilsToMagnitude": RSSCoilsToMagnitude()(image).flatten()[0].item(),
        "m4raw_coil_map_quality.map_hole_fraction": seen["rss"].flatten()[0].item(),
        "normalization.kspace_image_domain_scale": kspace_image_domain_scale(
            kspace[0], percentile=0.5
        ).item(),
    }


_NO_EPS_SITES = (
    "m4raw_noise_units.noise_unit_rss",
    "adapters.RSSCoilsToMagnitude",
    "m4raw_coil_map_quality.map_hole_fraction",
)


def test_p14_zero_image_owner_returns_sqrt_eps_four_sites_return_zero() -> None:
    values = _site_values(_image(0.0))
    assert values["owner"] == pytest.approx(_EPS**0.5, rel=1e-5)
    for site in _NO_EPS_SITES:
        assert values[site] == 0.0, site


def test_p14_zero_image_normalization_scale_matches_the_owner_for_two_coils() -> None:
    values = _site_values(_image(0.0))
    assert values["normalization.kspace_image_domain_scale"] == pytest.approx(
        values["owner"], rel=1e-5
    )


def test_p14_zero_image_one_coil_normalization_scale_skips_eps_and_clamps_to_eps() -> None:
    scale = kspace_image_domain_scale(fft2c(_image(0.0, coils=1))[0], percentile=0.5).item()
    assert scale == pytest.approx(_EPS, rel=1e-5)
    assert coil_combine_rss(_image(0.0, coils=1)).flatten()[0].item() == pytest.approx(
        _EPS**0.5, rel=1e-5
    )


def test_p14_small_image_the_owner_is_larger_by_the_eps_term() -> None:
    values = _site_values(_image(1e-4))
    plain = (2 * (1e-4) ** 2) ** 0.5
    with_eps = (2 * (1e-4) ** 2 + _EPS) ** 0.5
    assert values["owner"] == pytest.approx(with_eps, rel=1e-4)
    assert values["normalization.kspace_image_domain_scale"] == pytest.approx(with_eps, rel=1e-4)
    for site in _NO_EPS_SITES:
        assert values[site] == pytest.approx(plain, rel=1e-4), site
    assert values["owner"] / plain == pytest.approx(1.2247, rel=1e-3)


def test_p14_unit_scale_image_the_difference_is_below_float32_resolution_of_the_value() -> None:
    values = _site_values(_image(1.0))
    for site in _NO_EPS_SITES:
        assert abs(values["owner"] - values[site]) < 1e-6, site


def test_p14_owner_with_eps_zero_equals_the_inline_sites() -> None:
    image = _image(1e-4)
    plain = coil_combine_rss(image, eps=0.0).flatten()[0].item()
    values = _site_values(image)
    for site in _NO_EPS_SITES:
        assert values[site] == pytest.approx(plain, rel=1e-4), site


def test_p14_single_coil_adapter_returns_its_input_unchanged_owner_takes_the_magnitude() -> None:
    x = torch.full((1, 1, 2, 2), -3.0)
    assert torch.equal(RSSCoilsToMagnitude()(x), x)
    owner = coil_combine_rss(x.to(torch.complex64))
    assert owner.flatten().tolist() == pytest.approx([3.0] * 4, rel=1e-6)


def test_p14_real_input_adapter_returns_float32_for_float64_input() -> None:
    x = torch.full((1, 2, 2, 2), 3.0, dtype=torch.float64)
    assert RSSCoilsToMagnitude()(x).dtype == torch.float32

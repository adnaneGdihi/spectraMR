"""``brightness_as``: the brightness scale of another image of the same head."""

import torch

from spectramr.infrastructure.physics.low_field.brightness import brightness_as, inside_head


def _head(shift=0, tissues=(0.3, 0.6, 1.0), scalp=0.9):
    """A 128 x 128 head at 1.5 mm: scalp around three bands of tissue."""
    y, x = torch.meshgrid(torch.arange(128.0), torch.arange(128.0), indexing="ij")
    r = ((y - 64) ** 2 + (x - 64 - shift) ** 2).sqrt()
    image = torch.where(r < 60, scalp, 0.0)
    for radius, value in zip((54, 32, 16), tissues, strict=True):
        image = torch.where(r < radius, value, image)
    return image


def test_each_tissue_takes_the_brightness_it_has_in_the_other_scan():
    high, low = _head(), _head(shift=2, tissues=(0.5, 0.55, 0.8), scalp=2.0)
    out = brightness_as(high, high, low, inside_head(high, 1.5))
    for at, want in ((64, 0.8), (88, 0.55), (108, 0.5)):
        assert abs(float(out[64, at]) - want) < 0.02
    assert float(out[0, 0]) == 0.0
    # The scalp of the other scan, brighter than any tissue, does not reach the brain.
    assert float(out[(high > 0) & (high != 0.9)].max()) < 1.0


def test_an_image_keeps_its_own_brightness():
    high = _head() + 0.01 * torch.rand(128, 128, generator=torch.Generator().manual_seed(0))
    out = brightness_as(high, high, high, inside_head(high, 1.5))
    assert torch.allclose(out[high > 0.3], high[high > 0.3], atol=0.02)


def test_slices_without_an_inside_or_without_a_head_are_served():
    small = torch.where(_head() == 1.0, 1.0, 0.0)[:, 32:96]
    out = brightness_as(small, small, 0.5 * small, inside_head(small, 1.5))
    assert torch.allclose(out, 0.5 * small, atol=0.02)
    empty = torch.zeros(64, 64)
    assert torch.equal(brightness_as(empty, empty, empty, inside_head(empty, 1.5)), empty)

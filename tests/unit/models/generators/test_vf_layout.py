"""Block layout: channels are ``[re_1..re_C, im_1..im_C]``."""

import pytest
import torch

from spectramr.models.generators.vf_layout import block_to_complex, first_coil


@pytest.mark.parametrize("coils", [1, 2, 4])
def test_block_layout_round_trips_every_coil(coils: int) -> None:
    z = torch.randn(2, coils, 8, 8, dtype=torch.complex64)
    block = torch.cat([z.real, z.imag], dim=1)
    assert torch.equal(block_to_complex(block), z)
    assert block_to_complex(z) is z
    assert torch.equal(first_coil(block), z[:, :1])
    assert torch.equal(first_coil(z), z[:, :1])


def test_one_real_channel_has_a_zero_imaginary_part() -> None:
    x = torch.randn(2, 1, 8, 8)
    assert torch.equal(first_coil(x), torch.complex(x, torch.zeros_like(x)))

"""Nothing beyond the measured extent without a prior; the prior's part is returned by itself."""

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.multi_param.sharpening import SharpeningHead, measured_extent


def test_measured_extent_is_the_rectangle_between_the_outer_lines():
    mask = torch.zeros(2, 8, 8)
    mask[0, [2, 5], 1:7] = 1
    out = measured_extent(mask)
    assert out[0].sum(1).tolist() == [0, 0, 6, 6, 6, 6, 0, 0]
    assert not out[1].any()


def test_measured_only_adds_nothing_beyond_the_extent_and_the_prior_only_beyond():
    torch.manual_seed(0)
    image = torch.randn(1, 1, 16, 16, dtype=torch.complex64)
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., 4:12, :] = 1
    plain = SharpeningHead("measured_only")(image, mask)
    assert "added_detail" not in plain
    head = SharpeningHead("learned_prior")
    with torch.no_grad():
        head.out.weight.normal_()
    out = head(image, mask)
    beyond = fft2c(out["added_detail"].to(torch.complex64)) * mask
    # The real part of a high-pass over an asymmetric band leaves half of the mirrored edge row.
    assert (
        float(beyond[..., 5:11, :].detach().abs().max())
        < 1e-5
        < float(out["added_detail"].detach().abs().max())
    )
    torch.testing.assert_close(out["sharp"], plain["sharp"] + out["added_detail"])
    with pytest.raises(ValueError, match="sharpening"):
        SharpeningHead("sharper")

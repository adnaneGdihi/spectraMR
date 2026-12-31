"""The set encoder takes any number of contrasts and ignores the withheld ones."""

import torch

from spectramr.models.multi_param.set_fusion import SetFusion


def test_order_and_absent_contrasts_do_not_change_the_code():
    torch.manual_seed(0)
    net = SetFusion()
    x = torch.rand(2, 3, 8, 8)
    out = net(x, None, None)
    assert out.shape == (2, net.out_channels, 8, 8)
    torch.testing.assert_close(net(x[:, [2, 0, 1]], None, None), out)
    present = torch.tensor([[1.0, 1.0, 0.0]] * 2)
    torch.testing.assert_close(net(x, None, present), net(x[:, :2], None, None))

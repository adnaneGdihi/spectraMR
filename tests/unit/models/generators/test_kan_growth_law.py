"""The KAN growth law: the logistic law by default, a tabulated, trainable law when set."""

import torch

from spectramr.models.generators.kan_growth_law import F_MAX, G_MAX, NODES, KanGrowthLaw


def test_the_untrained_law_is_the_logistic_law():
    f, g = KanGrowthLaw().tables()
    assert f.shape == g.shape == (NODES,)
    torch.testing.assert_close(torch.stack((f, g)), torch.ones(2, NODES))


def test_coefficients_bend_one_curve_within_its_bounds_and_carry_gradients():
    law = KanGrowthLaw()
    law.set_coefficients(law.diffusion, torch.tensor([9.0] + [0.0] * 9))
    f, g = law.tables()
    torch.testing.assert_close(f, torch.ones(NODES))
    assert g[NODES // 2] > 1 and g.max() <= G_MAX and f.max() <= F_MAX and g.min() > 0
    g.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in law.parameters())

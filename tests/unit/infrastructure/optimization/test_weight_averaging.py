"""SPEC-LIFECYCLE-001 C2/C3: the streaming weight mean."""

import torch
from torch import nn

from spectramr.infrastructure.optimization.weight_averaging import WeightAverager


def _linear64(value: float) -> nn.Linear:
    layer = nn.Linear(3, 2).double()
    with torch.no_grad():
        layer.weight.copy_(torch.arange(6, dtype=torch.float64).reshape(2, 3) * value)
        layer.bias.fill_(value)
    return layer


def test_averaging_three_known_state_dicts_equals_their_mean_to_1e_7():
    states = [_linear64(v).state_dict() for v in (1.0, 4.0, 10.0)]
    avg = WeightAverager(_linear64(0.0))
    for sd in states:
        avg.add(sd)
    assert avg.n == 3
    for key in states[0]:
        mean = sum(sd[key] for sd in states) / 3
        assert torch.allclose(avg.module.state_dict()[key], mean, atol=1e-7, rtol=0)

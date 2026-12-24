"""``blend_shadow`` is the fused EMA lerp; the errors live in ``ema_errors``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from spectramr.infrastructure.optimization.ema_blend import _live_state, blend_shadow
from spectramr.infrastructure.optimization.ema_errors import EMAKeyMismatchError


def _linear(value: float) -> nn.Linear:
    layer = nn.Linear(2, 2)
    with torch.no_grad():
        layer.weight.fill_(value)
        layer.bias.fill_(value)
    return layer


def test_blend_moves_the_shadow_toward_the_live_model():
    shadow, live = _linear(0.0), _linear(1.0)
    blend_shadow(shadow, live, 0.75)
    assert torch.allclose(shadow.weight, torch.full((2, 2), 0.25))


def test_blend_raises_when_no_key_matches():
    live = nn.Sequential(_linear(1.0))  # keys carry a "0." prefix the shadow lacks
    with pytest.raises(EMAKeyMismatchError, match="share no state-dict keys"):
        blend_shadow(_linear(0.0), live, 0.5)


class _Tree(nn.Module):
    """Tied weights, a shared module, a non-persistent buffer and an absent bias."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(3, 3, bias=False)
        self.b = nn.Linear(3, 3)
        self.b.weight = self.a.weight
        self.shared = self.b
        self.norm = nn.BatchNorm1d(3)
        self.register_buffer("scratch", torch.zeros(2), persistent=False)


class _Renaming(nn.Linear):
    def _save_to_state_dict(self, destination, prefix, keep_vars):
        destination[prefix + "renamed"] = self.weight


def _with_hook() -> nn.Module:
    model = nn.Sequential(_linear(1.0))
    model[0]._register_state_dict_hook(lambda _m, sd, prefix, _meta: sd.pop(prefix + "bias"))
    return model


@pytest.mark.parametrize("build", [_Tree, _with_hook, lambda: nn.Sequential(_Renaming(2, 2))])
def test_live_state_matches_state_dict(build):
    model = build()
    expected, got = model.state_dict(), _live_state(model)
    assert list(got) == list(expected)
    assert all(got[k].data_ptr() == expected[k].data_ptr() for k in expected)

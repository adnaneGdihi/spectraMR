"""Scheme registry and the statistics each scheme draws (spec section 6 complex-pair rule)."""

from __future__ import annotations

import math

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.schemes import (
    INIT_SCHEME_REGISTRY,
    InitScheme,
    list_init_schemes,
    register_init_scheme,
    resolve_init_scheme,
)
from spectramr.models.layers.complex_conv import ComplexConv2d

GAINED = ("kaiming_normal", "kaiming_uniform", "xavier_normal", "xavier_uniform", "orthogonal")


def test_the_registered_set() -> None:
    assert list_init_schemes() == (
        "default",
        "kaiming_normal",
        "kaiming_uniform",
        "orthogonal",
        "trunc_normal",
        "xavier_normal",
        "xavier_uniform",
    )
    assert resolve_init_scheme("default").real is None
    assert resolve_init_scheme("default").reads == frozenset()


def test_unknown_name_lists_the_registry() -> None:
    with pytest.raises(KeyError, match="registered: \\['default'"):
        resolve_init_scheme("he_normal")


def test_a_second_callable_under_one_name_is_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_init_scheme("kaiming_normal", reads=frozenset())(lambda b, c, g: None)
    assert isinstance(INIT_SCHEME_REGISTRY["kaiming_normal"], InitScheme)


def _cfg(scheme: str, **kw) -> InitializationConfigSchema:
    if scheme in GAINED:
        kw.setdefault("nonlinearity", "relu")
    return InitializationConfigSchema(scheme=scheme, **kw)


def _target_std(scheme: str, fan_in: int, fan_out: int, gain: float, std: float) -> float:
    if scheme.startswith("kaiming"):
        return gain / math.sqrt(fan_in)
    if scheme.startswith("xavier"):
        return gain * math.sqrt(2.0 / (fan_in + fan_out))
    if scheme == "orthogonal":
        return gain / math.sqrt(max(fan_in, fan_out))  # rows of norm `gain` over max(rows, cols)
    return std


LAYERS = {
    "linear": (lambda: nn.Linear(1024, 1024), 1024, 1024),
    "conv": (lambda: nn.Conv2d(64, 64, 3), 576, 576),
}


@pytest.mark.parametrize("layer", sorted(LAYERS))
@pytest.mark.parametrize("scheme", [*GAINED, "trunc_normal"])
def test_real_layer_std_within_three_percent(scheme: str, layer: str) -> None:
    build, fan_in, fan_out = LAYERS[layer]
    module = nn.Sequential(build())
    initialize_weights(module, _cfg(scheme), seed=7)
    w = module[0].weight.detach()
    target = _target_std(scheme, fan_in, fan_out, math.sqrt(2.0), 0.02)
    assert abs(w.std().item() / target - 1.0) < 0.03
    assert torch.count_nonzero(module[0].bias) == 0


@pytest.mark.parametrize("scheme", [*GAINED, "trunc_normal"])
def test_complex_pair_matches_the_real_variance(scheme: str) -> None:
    """E|w|^2 of the complex weight equals the real scheme's variance at fan Cin*k^2."""
    module = nn.Sequential(ComplexConv2d(64, 64, 3))
    initialize_weights(module, _cfg(scheme), seed=7)
    conv = module[0]
    power = (conv.weight_real.detach() ** 2 + conv.weight_imag.detach() ** 2).mean().item()
    target = _target_std(scheme, 576, 576, math.sqrt(2.0), 0.02) ** 2
    assert abs(power / target - 1.0) < 0.03
    assert torch.count_nonzero(conv.bias_real) == 0 and torch.count_nonzero(conv.bias_imag) == 0


def test_orthogonal_rows_are_orthonormal_times_gain() -> None:
    module = nn.Sequential(nn.Linear(64, 64), nn.Conv2d(16, 32, 3), ComplexConv2d(16, 32, 3))
    cfg = _cfg("orthogonal", nonlinearity="tanh")
    initialize_weights(module, cfg, seed=3)
    gain2 = (5.0 / 3.0) ** 2
    lin = module[0].weight.detach().double()
    assert torch.allclose(lin @ lin.T, gain2 * torch.eye(64, dtype=torch.float64), atol=1e-5)
    conv = module[1].weight.detach().double().reshape(32, -1)
    assert torch.allclose(conv @ conv.T, gain2 * torch.eye(32, dtype=torch.float64), atol=1e-5)
    c = module[2]
    z = torch.complex(c.weight_real.detach().double(), c.weight_imag.detach().double())
    z = z.reshape(32, -1)
    assert torch.allclose(z @ z.mH, gain2 * torch.eye(32, dtype=torch.complex128), atol=1e-5)


def test_trunc_normal_draws_the_declared_std_up_to_the_schema_bound() -> None:
    """The truncation is absolute [-2, 2]; std is capped at 0.5 so it stays beyond 4 std."""
    module = nn.Sequential(nn.Linear(256, 256))
    initialize_weights(module, _cfg("trunc_normal", std=0.5), seed=1)
    w = module[0].weight.detach()
    assert w.abs().max().item() <= 2.0
    assert abs(w.std().item() - 0.5) < 0.01
    with pytest.raises(ValidationError, match=r"less than or equal to 0\.5"):
        _cfg("trunc_normal", std=0.6)


def test_bias_keep_leaves_biases_bit_equal() -> None:
    module = nn.Sequential(nn.Linear(16, 16), ComplexConv2d(4, 4, 3))
    before = [module[0].bias.clone(), module[1].bias_real.clone(), module[1].bias_imag.clone()]
    report = initialize_weights(module, _cfg("kaiming_uniform", bias="keep"), seed=1)
    after = [module[0].bias, module[1].bias_real, module[1].bias_imag]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert set(report.skipped["bias_kept"]) == {"0.bias", "1.bias_real", "1.bias_imag"}


def test_targets_filter_by_kind() -> None:
    module = nn.Sequential(nn.Linear(8, 8), nn.Conv2d(2, 2, 3))
    conv_before = module[1].weight.clone()
    report = initialize_weights(module, _cfg("xavier_normal", targets=["linear"]), seed=1)
    assert torch.equal(module[1].weight, conv_before)
    assert report.reinitialised == {"Linear": 2}

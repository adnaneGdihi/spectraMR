"""Each value equals the inline formula the strategies used."""

import torch

from spectramr.core.metrics.registry import shared_metric

CPU = torch.device("cpu")


def test_scalar_quotients_keep_python_float_arithmetic() -> None:
    assert shared_metric("offset_quotient", CPU)(0.3, 0.7) == 0.3 / (0.7 + 1e-8)
    assert shared_metric("floored_quotient", CPU)(0.3, 0.7) == 0.3 / max(0.7, 1e-12)
    assert shared_metric("floored_quotient", CPU)(2.0, 0.0) == 2.0 / 1e-12


def test_sum_squared_error_matches_the_inline_formula() -> None:
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 1, 8, 8, generator=g), torch.randn(2, 1, 8, 8, generator=g)
    assert torch.equal(shared_metric("sum_squared_error", CPU)(a, b), (a - b).pow(2).sum())


def test_path_ratio_is_one_on_a_straight_line() -> None:
    g = torch.Generator().manual_seed(1)
    x0, x1 = torch.randn(3, 1, 8, 8, generator=g), torch.randn(3, 1, 8, 8, generator=g)
    chord = (x1 - x0).flatten(1).norm(dim=1).clamp_min(1e-12)
    ratio = shared_metric("path_length_chord_ratio", CPU)
    assert torch.equal(ratio(x1, x0, path_length=chord * 2.0), chord * 2.0 / chord)
    torch.testing.assert_close(ratio(x1, x0, path_length=chord), torch.ones(3))

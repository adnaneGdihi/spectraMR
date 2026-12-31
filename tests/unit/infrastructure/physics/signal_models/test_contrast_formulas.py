"""Each formula against an independent expression; a contrast without one is refused."""

import math

import pytest
import torch

from spectramr.infrastructure.physics.signal_models.contrast_formulas import (
    CONTRAST_FORMULAS,
    contrast_signal,
    formula_of,
)
from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_signal


def test_formulas_match_the_closed_forms():
    one = torch.ones(1, 1, 1, 1)
    maps = {"t1_ms": 900 * one, "t2_ms": 80 * one, "pd": 0.7 * one, "adc": 1e-3 * one}
    params = torch.tensor([[[500.0, 15.0, 0.0, 0.0], [2500.0, 20.0, 500.0, 1000.0]]])
    out = contrast_signal(maps, ["spin_echo", "inversion_recovery"], params)
    se = spin_echo_signal(900 * one, 80 * one, 0.7 * one, 1e-3 * one, [(500.0, 15.0, 0.0)])
    ir = 0.7 * abs(1 - 2 * math.exp(-500 / 900) + math.exp(-2500 / 900))
    ir *= math.exp(-20 / 80) * math.exp(-1.0)
    torch.testing.assert_close(out[:, :1], se)
    assert float(out[0, 1, 0, 0]) == pytest.approx(ir, rel=1e-6)


@pytest.mark.parametrize("row", [{"family": "gradient_echo"}, {"minutes": 2.0}, {"asl": ["label"]}])
def test_a_contrast_without_a_formula_is_refused(row):
    with pytest.raises(ValueError, match="no signal formula"):
        formula_of(row)
    assert formula_of({"TR_ms": 1.0}) == "spin_echo"


def test_a_fast_spin_echo_is_inverted_only_with_an_inversion_time():
    t1, t2, pd = (torch.tensor([v]) for v in (900.0, 80.0, 1.0))
    echo = CONTRAST_FORMULAS["fast_spin_echo"]
    for ti, name in ((0.0, "spin_echo"), (1655.0, "inversion_recovery")):
        args = (t1, t2, pd, 7500.0, 98.0, torch.tensor([ti]))
        torch.testing.assert_close(echo(*args), CONTRAST_FORMULAS[name](*args))

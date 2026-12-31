"""The validation seam on estimators whose sensitivity is known."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from spectramr.config.schemas.change_probe import (
    ChangeProbeConfigSchema,
    PairDifferenceConfigSchema,
)
from spectramr.core.metrics.change_sensitivity import CHANGE_RULES, PAIR_METRICS
from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.training.strategies.mixins.validation_change import change_sums
from tests.unit.core.metrics.change_phantom import maps, repetitions

NAMES = tuple(CHANGE_RULES)
PROBE = ChangeProbeConfigSchema(pair_difference=PairDifferenceConfigSchema())


def _measure(f: Callable, *, step: int = 1, slices: int = 24) -> dict[str, float]:
    a, b, c = repetitions(slices)
    keep = torch.zeros(a.shape[-1])
    keep[::step] = 1
    keep[40:56] = 1
    a, b = (as_interleaved(v * keep) for v in (a, b))
    sums = change_sums(
        NAMES,
        PROBE,
        f,
        visits=(a, b),
        outputs=(f(a), f(b)),
        unread=as_interleaved(c),
        maps=maps().expand(slices, -1, -1, -1),
    )
    return {name: rule(sums) for name, (_, rule) in CHANGE_RULES.items()}


def test_the_identity_sits_at_the_floor() -> None:
    m = _measure(lambda x: x)
    assert m["change_gain"] == pytest.approx(1.0, abs=0.01)
    assert m["change_mdc"] == pytest.approx(m["change_mdc_input"], rel=1e-3)
    assert m["change_efficiency_input"] == pytest.approx(1.0, abs=0.15)
    assert m["pair_change_gain"] == pytest.approx(1.0, abs=0.02)
    assert m["pair_change_mdc"] == pytest.approx(m["change_mdc_input"], rel=0.05)


def test_scaling_the_output_changes_gain_and_not_the_detectable_change() -> None:
    whole, half = _measure(lambda x: x), _measure(lambda x: 0.5 * x)
    assert half["change_gain"] == pytest.approx(0.5, abs=0.01)
    assert half["change_null_sd"] == pytest.approx(0.5 * whole["change_null_sd"], rel=1e-3)
    assert half["change_mdc"] == pytest.approx(whole["change_mdc"], rel=1e-3)


def test_a_constant_output_has_no_detectable_change() -> None:
    m = _measure(lambda x: torch.ones_like(x))
    assert m["change_null_sd"] == 0.0
    assert m["change_gain"] == 0.0
    assert m["change_mdc"] != m["change_mdc"]


def test_undersampled_raw_data_stays_at_its_own_floor() -> None:
    m = _measure(lambda x: x, step=4)
    assert m["change_efficiency_input"] == pytest.approx(1.0, abs=0.15)
    assert m["change_gain"] < 0.99
    assert m["change_mdc_floor"] > _measure(lambda x: x)["change_mdc_floor"]


def test_pair_metrics_need_the_solve_and_the_maps() -> None:
    a, b, c = repetitions(1)
    args = {"visits": (a, b), "outputs": (a, b), "unread": c}
    with pytest.raises(ValueError, match="pair_difference"):
        change_sums(("pair_error",), ChangeProbeConfigSchema(), lambda x: x, maps=maps(), **args)
    with pytest.raises(ValueError, match="coil maps"):
        change_sums(("pair_error",), PROBE, lambda x: x, maps=None, **args)


def _against_full(f: Callable, keep: torch.Tensor | float = 1.0) -> dict[str, float]:
    later, earlier, third = (as_interleaved(v) for v in repetitions(24))
    later = later * keep
    names = tuple(n for n in NAMES if n not in PAIR_METRICS)
    sums = change_sums(
        names,
        ChangeProbeConfigSchema(earlier_visit="full"),
        lambda x: f(x, earlier),
        visits=(earlier, later),
        outputs=(earlier, f(later, earlier)),
        unread=third,
        maps=None,
    )
    return {name: CHANGE_RULES[name][1](sums) for name in names}


def test_blending_in_the_earlier_visit_does_not_lower_the_detectable_change() -> None:
    whole, blended = _against_full(lambda x, e: x), _against_full(lambda x, e: 0.6 * x + 0.4 * e)
    assert whole["change_gain"] == pytest.approx(1.0, abs=0.01)
    assert whole["change_mdc"] == pytest.approx(whole["change_mdc_input"], rel=1e-3)
    assert blended["change_gain"] == pytest.approx(0.6, abs=0.01)
    assert blended["change_mdc"] == pytest.approx(whole["change_mdc"], rel=1e-3)


def test_copying_the_unmeasured_lines_scores_the_measured_lines() -> None:
    """The bar for a network that reads the earlier visit: this needs no network."""
    keep = torch.zeros(repetitions(1)[0].shape[-1])
    keep[::4] = 1
    keep[40:56] = 1
    m = _against_full(lambda x, e: x + e * (1 - keep), keep)
    assert m["change_mdc"] == pytest.approx(m["change_mdc_input"], rel=0.05)

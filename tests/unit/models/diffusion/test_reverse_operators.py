"""The train-equals-sample rule: which sampler operators engage, and the selector's refusal."""

from __future__ import annotations

import pytest

from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics

pytestmark = pytest.mark.unit


def test_the_default_sampler_engages_only_data_consistency() -> None:
    from spectramr.models.diffusion.reverse_operators import engaged_operators

    physics = resolve_reverse_physics("replace_freeze_dc", "hard")
    assert engaged_operators(physics, "hard", 0.0) == {"data_consistency"}


@pytest.mark.parametrize(
    ("knobs", "sigma", "operator"),
    [
        ({"decay_envelope": "per_sample"}, 0.0, "decay_envelope"),
        ({"projection": "spirit"}, 0.0, "projection"),
        ({"dc_trust": "fitted_decay", "decay_envelope": "per_sample"}, 0.0, "fitted_trust"),
        ({}, 0.05, "step_noise"),
    ],
)
def test_the_selector_refuses_output_through_an_untrained_operator(knobs, sigma, operator) -> None:
    """Every operator is refused when the forward runs DC alone; only step noise when it runs the
    per-call pipeline."""
    from spectramr.models.diffusion.reverse_operators import (
        engaged_operators,
        refuse_inference_only_for_selection,
        trained_operators,
    )

    dc = "noise_adaptive" if "dc_trust" in knobs else "hard"
    engaged = engaged_operators(
        resolve_reverse_physics("replace_freeze_dc", dc, **knobs), dc, sigma
    )
    assert operator in engaged
    with pytest.raises(ValueError, match=operator):
        refuse_inference_only_for_selection(engaged, trained_operators(False))
    if operator == "step_noise":
        with pytest.raises(ValueError, match=operator):
            refuse_inference_only_for_selection(engaged)
    else:
        refuse_inference_only_for_selection(engaged)


def test_the_training_host_switches_off_exactly_the_inference_only_operators() -> None:
    from spectramr.models.diffusion import reverse_operators as ops

    assert ops.training_overrides() == {"sampler_sigma": 0.0}
    assert ops.trained_operators() | {"step_noise"} == set(ops.SAMPLER_OPERATORS)


def test_an_inference_only_operator_without_a_training_switch_raises(monkeypatch) -> None:
    from spectramr.models.diffusion import reverse_operators as ops

    monkeypatch.setitem(ops.SAMPLER_OPERATORS, "projection", "inference_only")
    with pytest.raises(ValueError, match="no training switch"):
        ops.training_overrides()


def test_the_selector_reads_output_through_trained_operators_only() -> None:
    from spectramr.models.diffusion.reverse_operators import refuse_inference_only_for_selection

    refuse_inference_only_for_selection(frozenset({"data_consistency"}))
    refuse_inference_only_for_selection(frozenset())


def test_an_operator_with_no_declared_placement_raises() -> None:
    from spectramr.models.diffusion.reverse_operators import inference_only_operators

    with pytest.raises(ValueError, match="no declared placement"):
        inference_only_operators(frozenset({"clip"}))

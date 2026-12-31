"""The policy network: one output row per state, strengths in (0, 1)."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

from spectramr.models.generators.degradation_policy import DegradationPolicyNet


def test_heads_split_the_output_per_axis() -> None:
    net = DegradationPolicyNet(axes="abc", attributes="de", hidden=8)
    out = net(torch.zeros(5, 6))
    assert out.shape == (5, 10)
    heads = net.heads(out)
    assert cast(torch.Tensor, heads.on.logits).shape == heads.strength.mean.shape == (5, 3)
    assert heads.value.shape == (5,)
    assert bool(((heads.strength.mean > 0) & (heads.strength.mean < 1)).all())
    assert bool((heads.strength.concentration1 >= 1).all())


def test_weights_refuse_a_network_that_means_something_else() -> None:
    saved = DegradationPolicyNet(axes="ab", attributes="de").state_dict()
    DegradationPolicyNet(axes="ab", attributes="de").load_state_dict(saved)
    for other in ({"axes": "ba"}, {"method": "regression"}):
        with pytest.raises(ValueError, match="trained for something else"):
            DegradationPolicyNet(
                **cast(dict[str, Any], {"axes": "ab", "attributes": "de", **other})
            ).load_state_dict(saved)


def test_a_range_is_saved_with_the_weights_and_its_absence_changes_nothing() -> None:
    plain = DegradationPolicyNet(axes="ab", attributes="de")
    assert set(plain.get_extra_state()) == {"axes", "attributes", "method", "intensity_percentile"}
    ranged = DegradationPolicyNet(
        axes="ab", attributes="de", severity_axes={"a": {"start": 0.0, "end": 2.0}}
    )
    with pytest.raises(ValueError, match="severity_axes"):
        plain.load_state_dict(ranged.state_dict())
    with pytest.raises(ValueError, match="severity_axes"):
        ranged.load_state_dict(plain.state_dict())

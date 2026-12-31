from __future__ import annotations

import dataclasses

import pytest
import torch

from spectramr.infrastructure.training.strategies import engine


@pytest.mark.parametrize(
    "name", ["PreparedInputs", "Prediction", "LossInputs", "StepContext", "StepResult"]
)
def test_values_are_frozen(name):
    cls = getattr(engine, name)
    value = cls(**{f.name: torch.zeros(()) for f in dataclasses.fields(cls)})

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, dataclasses.fields(cls)[0].name, None)

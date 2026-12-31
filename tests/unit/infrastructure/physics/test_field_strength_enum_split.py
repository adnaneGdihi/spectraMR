
from __future__ import annotations

import pytest

from spectramr.infrastructure.physics.field_simulation import (
    FieldStrength as NumericFieldStrength,
)


def test_numeric_field_strength_carries_t_values() -> None:
    """The off-resonance enum's values are numeric T (tesla)."""
    assert NumericFieldStrength.T3_0.value == pytest.approx(3.0)
    assert NumericFieldStrength.T1_5.value == pytest.approx(1.5)
    assert NumericFieldStrength.T0_064.value == pytest.approx(0.064)

"""Tests for the v6.1 schema bump.

Targets ``spectramr.config.schemas.physics`` (new sub-schemas).

v6.1 is a strict additive superset of v6.0 — every v6.0 YAML loads
unchanged. See ``TODO/integration_plan_ulf_cheap_fast_mri.md §0.1``.

Categories:

- ``ConcomitantFieldConfig`` defaults and constraints
- ``RelaxationPriorsConfig`` defaults
- ``PhysicsConfigSchema`` exposes the new sub-blocks
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.physics import (
    ConcomitantFieldConfig,
    PhysicsConfigSchema,
    RelaxationPriorsConfig,
)


# ---------------------------------------------------------------------------
# ConcomitantFieldConfig
# ---------------------------------------------------------------------------


def test_concomitant_field_defaults_disabled() -> None:
    """Default state is ``enabled=False`` (v6.0 parity)."""
    cfg = ConcomitantFieldConfig()
    assert cfg.enabled is False
    assert cfg.max_gradient_T_per_m == 0.040
    assert cfg.waveform_uri is None


def test_concomitant_field_zero_gradient_rejected() -> None:
    """``max_gradient_T_per_m`` must be > 0."""
    with pytest.raises(ValidationError):
        ConcomitantFieldConfig(max_gradient_T_per_m=0.0)


def test_concomitant_field_frozen() -> None:
    """Schema is frozen — mutation raises."""
    cfg = ConcomitantFieldConfig()
    with pytest.raises(ValidationError):
        cfg.enabled = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RelaxationPriorsConfig
# ---------------------------------------------------------------------------


def test_relaxation_priors_defaults_disabled() -> None:
    """Default state is fully disabled."""
    cfg = RelaxationPriorsConfig()
    assert cfg.enabled is False
    assert cfg.t1_table_uri is None
    assert cfg.t2_table_uri is None


def test_relaxation_priors_round_trip() -> None:
    """Custom URIs persist through construction."""
    cfg = RelaxationPriorsConfig(
        enabled=True,
        t1_table_uri="data/priors/t1.json",
        t2_table_uri="data/priors/t2.json",
    )
    assert cfg.enabled is True
    assert cfg.t1_table_uri == "data/priors/t1.json"


# ---------------------------------------------------------------------------
# PhysicsConfigSchema integration
# ---------------------------------------------------------------------------


def test_physics_config_exposes_v61_subblocks() -> None:
    """``PhysicsConfigSchema`` now has the v6.1 sub-blocks."""
    physics = PhysicsConfigSchema()
    assert isinstance(physics.concomitant, ConcomitantFieldConfig)
    assert isinstance(physics.relaxation_priors, RelaxationPriorsConfig)
    assert physics.gradient_waveform_uri is None


def test_physics_config_v60_yaml_still_loads() -> None:
    """A v6.0-shaped physics dict still validates (backward-compat)."""
    # Just the v6.0 sub-set; the v6.1 fields take their defaults.
    physics = PhysicsConfigSchema(field_strength=0.064)
    assert physics.field_strength == 0.064
    assert physics.concomitant.enabled is False  # default-disabled

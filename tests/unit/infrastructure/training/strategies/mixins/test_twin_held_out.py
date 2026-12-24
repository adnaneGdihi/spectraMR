"""``TwinSeverityLevels``: SEVERITY through the training twin; other kinds defer to the base."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.config.schemas.physics import DigitalTwinConfig, MultiAcquisitionConfig
from spectramr.config.schemas.validation import ValidationGatesConfigSchema
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.multi_acquisition import MultiAcquisitionSimulator
from spectramr.infrastructure.training.strategies.mixins.twin_held_out import (
    severity_axes,
    severity_axes_blocker,
)
from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    ConcreteVirtualFiducialStrategy as VirtualFiducial,
)


def _config(
    twin: DigitalTwinConfig, grid: list[float], axes: list[str] | None = None
) -> SimpleNamespace:
    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=bool(grid),
        held_out_severity_grid=grid or None,
        held_out_severity_axes=axes,
    )
    return SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        model=SimpleNamespace(model_kwargs={}),
        physics=SimpleNamespace(digital_twin=twin),
    )


def test_severity_is_served_on_an_enabled_twin_within_bounds() -> None:
    twin = DigitalTwinConfig(enabled=True, enable_motion=True, enable_b0=True, b0_strength=0.3)
    assert (
        VirtualFiducial.held_out_level_blocker(
            _config(twin, [1.5, 2.0, 3.0]), HeldOutLevelKind.SEVERITY
        )
        is None
    )


def test_the_largest_level_is_the_one_checked_against_the_bound() -> None:
    twin = DigitalTwinConfig(enabled=True, enable_b0=True, b0_strength=0.8)
    assert (
        VirtualFiducial.held_out_level_blocker(_config(twin, [2.0]), HeldOutLevelKind.SEVERITY)
        is None
    )
    found = VirtualFiducial.held_out_level_blocker(
        _config(twin, [2.0, 3.0]), HeldOutLevelKind.SEVERITY
    )
    assert found is not None and "b0 x3" in found


def test_other_kinds_defer_to_the_base_refusal() -> None:
    twin = DigitalTwinConfig(enabled=True, enable_motion=True)
    kind = HeldOutLevelKind.ACCELERATION
    found = VirtualFiducial.held_out_level_blocker(_config(twin, [2.0]), kind)
    assert found == f"ConcreteVirtualFiducialStrategy has no held-out {kind} operator"
    # VF validation corrupts the target with its own twin, so the loaded input is not scored.
    found = VirtualFiducial.held_out_level_blocker(
        _config(twin, [2.0]), HeldOutLevelKind.VALIDATION_TWIN
    )
    assert found is not None and "does not score the loaded input" in found


def test_the_default_axes_name_what_the_simulator_reads() -> None:
    sr = MultiAcquisitionConfig(enabled=True, method="subvoxel_sr")
    found = severity_axes_blocker(MultiAcquisitionSimulator, sr, _config(None, [2.0]))
    assert found is not None and "subvoxel_shift" in found
    assert "held_out_severity_axes" in found
    motion = DigitalTwinConfig(enable_motion=True)
    assert severity_axes_blocker(DigitalTwinSimulator, motion, _config(motion, [])) is None


def test_declared_axes_replace_the_default() -> None:
    twin = DigitalTwinConfig(enabled=True, enable_motion=True, enable_noise=True)
    assert severity_axes(DigitalTwinSimulator, twin, _config(twin, [1.5])) == ("motion",)
    declared = _config(twin, [1.5], ["noise"])
    assert severity_axes(DigitalTwinSimulator, twin, declared) == ("noise",)
    assert VirtualFiducial.held_out_level_blocker(declared, HeldOutLevelKind.SEVERITY) is None


def test_a_declared_axis_the_twin_does_not_read_is_refused() -> None:
    twin = DigitalTwinConfig(enabled=True, enable_motion=True, enable_b0=False)
    found = VirtualFiducial.held_out_level_blocker(
        _config(twin, [1.5], ["b0"]), HeldOutLevelKind.SEVERITY
    )
    assert found is not None and "does not read b0" in found


def test_the_operator_holds_the_twin_at_the_level_on_the_resolved_axes() -> None:
    twin_cfg = DigitalTwinConfig(enabled=True, enable_motion=True, enable_noise=True)
    strat = VirtualFiducial.__new__(VirtualFiducial)
    strat.config = _config(twin_cfg, [2.0], ["noise"])
    seen: list[dict] = []

    class _Twin:
        @contextlib.contextmanager
        def at_severity(self, levels):
            seen.append(dict(levels))
            yield

    strat.simulator = _Twin()
    with strat.held_out_level(HeldOutLevelKind.SEVERITY, 2.0):
        pass
    assert seen == [{"noise": 2.0}]
    with pytest.raises(NotImplementedError):
        strat.held_out_level(HeldOutLevelKind.VALIDATION_TWIN, 2.0)

"""WS1-core-03: held_out_severity_eval — the H4 robustness eval reads the held-out
rungs from validation.gates.held_out_accelerations, gated on the validation flag, so
non-opted-in arms are unaffected; neither the severity grid nor the retired
model_kwargs location is read."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
)


def _stub(enabled, accel, *, legacy=None, grid=None):
    mk = {"digital_twin_kwargs": {"held_out_severity_grid": legacy}} if legacy else {}
    return SimpleNamespace(
        config=SimpleNamespace(
            validation=SimpleNamespace(
                gates=SimpleNamespace(
                    held_out_severity_eval=enabled,
                    held_out_accelerations=accel,
                    held_out_severity_grid=grid,
                )
            ),
            model=SimpleNamespace(model_kwargs=mk),
        )
    )


def test_disabled_returns_empty() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(_stub(False, [64, 128])) == []


def test_enabled_returns_grid_as_floats() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(
        _stub(True, [64, 128])
    ) == [64.0, 128.0]


def test_enabled_but_no_grid_returns_empty() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(_stub(True, None)) == []


def test_enabled_empty_grid_returns_empty() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(_stub(True, [])) == []


def test_the_retired_model_kwargs_grid_is_never_read() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(_stub(True, None, legacy=[64])) == []


def test_the_severity_grid_is_not_read_as_accelerations() -> None:
    assert DiffusionTrainingStrategy._held_out_acceleration_points(_stub(True, None, grid=[6])) == []

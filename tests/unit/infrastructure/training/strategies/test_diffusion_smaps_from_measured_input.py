"""Conditioning coil maps are calibrated from the measured input, never from the target.

On M4Raw the target is the NEX mean of every repetition, including the ones a
held-out-repetition judge scores against, and deployment has only the measurement.
Training used to read the ``kspace`` alias, else ``target_batch``; validation read
``target_batch``. Both now go through ``_smaps_from_measured_input(input_batch)``,
which reads the input's full ACS by default and only the ladder's guaranteed core
under ``calibration_region: guaranteed_core``.
"""

from __future__ import annotations

import ast
import textwrap
from types import SimpleNamespace

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics import calibration_core
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

from ._diffusion_source import method_source

pytestmark = pytest.mark.unit

_B, _C, _H, _W = 2, 4, 32, 32
_CORE_LINES = 8


def _core_plane(*_a) -> torch.Tensor:
    """``[1, 1, H, W]``: the centred phase-encode columns every mask keeps."""
    plane = torch.zeros(1, 1, _H, _W)
    plane[..., _W // 2 - _CORE_LINES // 2 : _W // 2 + _CORE_LINES // 2] = 1.0
    return plane


class _StopError(Exception):
    """Ends ``_prepare_diffusion_inputs`` once the maps are calibrated."""


def _input_kspace() -> torch.Tensor:
    """Finite real/imag-interleaved ``(B, 2C, H, W)`` k-space with a dense centre."""
    g = torch.Generator().manual_seed(0)
    return torch.randn(_B, 2 * _C, _H, _W, generator=g)


def _strategy(
    degradation_source: str = "input",
    acs_size: int = 8,
    region: str = "guaranteed_core",
) -> DiffusionTrainingStrategy:
    strat = object.__new__(DiffusionTrainingStrategy)
    strat.config = SimpleNamespace(
        model=SimpleNamespace(model_type="kspace_cold_diffusion"),
        physics=SimpleNamespace(
            coil_processing=SimpleNamespace(
                estimation=SimpleNamespace(
                    method="power_iter", acs_size=acs_size, calibration_region=region
                )
            )
        ),
    )
    strat.loop_state = LoopState()
    strat._cached_log_interval = 1000
    strat._cached_normalize_kspace = False
    strat._contrast_idx_from_batch = lambda *_a: None
    strat._is_cold_diffusion = lambda: True
    strat._is_latent_diffusion = lambda: False
    strat._cold_degradation_source = lambda: degradation_source
    strat._check_acquired_lines = lambda *_a: None
    strat._acquired_plane_of = lambda *_a: None
    strat._kspace_log_scaled_for_maps = lambda: False

    def q_sample(x, _t, **_kwargs):
        return x, torch.ones_like(x)

    strat.env = SimpleNamespace(
        generator=SimpleNamespace(
            kspace_process=SimpleNamespace(
                q_sample=q_sample, guaranteed_core_plane=_core_plane, calibration_readings={}
            )
        )
    )
    return strat


def _spy(monkeypatch) -> list:
    """Record what the estimator is handed and what it returns, then stop the method."""
    seen: list = []
    real = calibration_core.estimate_smaps_from_measurement

    def spy(measurement, **kwargs):
        maps = real(measurement, **kwargs)
        seen.append((measurement, maps))
        raise _StopError

    monkeypatch.setattr(calibration_core, "estimate_smaps_from_measurement", spy)
    return seen


def _run(strat, input_batch, target_batch) -> None:
    sentinel = torch.full_like(target_batch, float("nan"))
    batch_data = {"timestep": torch.zeros(_B, dtype=torch.long), "kspace": sentinel}
    with pytest.raises(_StopError):
        strat._prepare_diffusion_inputs(input_batch, target_batch, _B, 7, 0, batch_data)


def test_training_maps_come_from_the_input_not_the_target(monkeypatch) -> None:
    """Planted: the target and the ``kspace`` alias are NaN; only the input is finite."""
    seen = _spy(monkeypatch)
    x = _input_kspace()
    _run(_strategy(), x, torch.full_like(x, float("nan")))

    (measurement, maps) = seen[0]
    assert torch.equal(measurement, x * _core_plane())
    assert maps.shape == (_B, _C, _H, _W) and torch.is_complex(maps)
    assert torch.isfinite(maps.real).all() and torch.isfinite(maps.imag).all()


def test_training_maps_ignore_the_target_under_target_degradation(monkeypatch) -> None:
    """With ``degradation_source: target`` the input still owns calibration."""
    seen = _spy(monkeypatch)
    x = _input_kspace()
    _run(_strategy("target"), x, torch.full_like(x, float("nan")))
    assert torch.equal(seen[0][0], x * _core_plane())


def test_the_default_region_reads_the_input_unchanged(monkeypatch) -> None:
    """``full_input_acs``: the calibration runs before this knob are reproduced exactly."""
    seen = _spy(monkeypatch)
    x = _input_kspace()
    _run(_strategy(region="full_input_acs"), x, torch.full_like(x, float("nan")))
    assert seen[0][0] is x


def test_the_maps_read_only_the_guaranteed_core() -> None:
    """Planted: k-space outside the core changes; the maps must not."""
    x = _input_kspace()
    outside = x + 5.0 * (1 - _core_plane()) * torch.randn_like(x)
    first = _strategy()._smaps_from_measured_input(x)
    assert torch.allclose(first, _strategy()._smaps_from_measured_input(outside))


def test_an_acs_box_wider_than_the_core_is_refused() -> None:
    with pytest.raises(ConfigurationError, match=r"acs_size=24 .* centred 8x8 box"):
        _strategy(acs_size=24)._smaps_from_measured_input(_input_kspace())


def test_training_raises_without_a_measured_input(monkeypatch) -> None:
    _spy(monkeypatch)
    target = _input_kspace()
    batch_data = {"timestep": torch.zeros(_B, dtype=torch.long), "kspace": target}
    with pytest.raises(ValueError, match="measured input"):
        _strategy("target")._prepare_diffusion_inputs(None, target, _B, 7, 0, batch_data)


def test_the_helper_refuses_a_missing_input() -> None:
    with pytest.raises(ValueError, match="measured input"):
        _strategy()._smaps_from_measured_input(None)


def _maps_call_args(method) -> list[str]:
    tree = ast.parse(textwrap.dedent(method_source(method)))
    return [
        ast.unparse(arg)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_smaps_from_measured_input"
        for arg in node.args
    ]


@pytest.mark.parametrize(
    "method_name", ["_prepare_diffusion_inputs", "_generate_validation_prediction"]
)
def test_training_and_validation_share_one_calibration_source(method_name: str) -> None:
    """Validation must grade with the maps training conditioned on (non-negotiable 17)."""
    method = getattr(DiffusionTrainingStrategy, method_name)
    assert _maps_call_args(method) == ["input_batch"], method_name
    src = textwrap.dedent(method_source(method))
    assert "acs_kspace = target_batch" not in src
    assert 'batch_data.get("kspace")' not in src


def test_the_source_scan_is_red_on_the_retired_shape() -> None:
    """The scan above must catch a target-sourced call (non-negotiable 15)."""

    def retired(self, input_batch, target_batch):
        return self._smaps_from_measured_input(target_batch)

    assert _maps_call_args(retired) == ["target_batch"]


def _count_estimates(monkeypatch) -> list:
    calls: list = []
    real = calibration_core.estimate_smaps_from_measurement

    def counting(measurement, **kwargs):
        calls.append(measurement)
        return real(measurement, **kwargs)

    monkeypatch.setattr(calibration_core, "estimate_smaps_from_measurement", counting)
    return calls


def test_the_rungs_of_one_batch_share_one_estimate(monkeypatch) -> None:
    """Each validation rung asks for the same input's maps; the estimator runs once."""
    calls = _count_estimates(monkeypatch)
    strat, x = _strategy(), _input_kspace()
    first = strat._smaps_from_measured_input(x)
    assert all(strat._smaps_from_measured_input(x) is first for _ in range(3))
    assert len(calls) == 1
    assert torch.equal(first, _strategy()._smaps_from_measured_input(x.clone()))


def test_a_new_or_rewritten_input_is_estimated_again(monkeypatch) -> None:
    """Planted: an equal-valued new tensor and an in-place write both miss the memo."""
    calls = _count_estimates(monkeypatch)
    strat, x = _strategy(), _input_kspace()
    strat._smaps_from_measured_input(x)
    strat._smaps_from_measured_input(x.clone())
    x.mul_(2.0)
    rescaled = strat._smaps_from_measured_input(x)
    assert len(calls) == 3
    assert torch.equal(rescaled, _strategy()._smaps_from_measured_input(x.clone()))


def test_closing_the_validation_pass_releases_the_map_memos() -> None:
    from spectramr.infrastructure.physics import coil_sensitivity

    strat, x = _strategy(), _input_kspace()
    maps = strat._smaps_from_measured_input(x)
    coil_sensitivity.smaps_kspace_spectrum(maps)
    assert len(strat._input_maps_memo) == 1 and len(coil_sensitivity._SPECTRUM_MEMO) >= 1
    assert strat.finalize_validation() == {}
    assert len(strat._input_maps_memo) == 0 and len(coil_sensitivity._SPECTRUM_MEMO) == 0

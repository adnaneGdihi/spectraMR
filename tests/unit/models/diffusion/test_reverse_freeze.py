"""High-acceleration freeze (``model.model_kwargs.reverse_freeze_from_acceleration``).

Planted violations (non-negotiable 15):

* the key under a mode that already writes once -> raises (unread knob);
* a threshold that is not a finite number above 1 -> raises;
* at or above the threshold a revisiting mode must return exactly what
  ``replace_freeze_dc`` returns; a loop that kept revisiting would differ, because
  the stand-in predicts a different constant at every timestep.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.models.diffusion.cold_rung import schedule_accelerator
from spectramr.models.diffusion.kspace_process import (
    KSpaceUndersamplingProcess,
    PhysicsInformedColdDiffusion,
)
from spectramr.models.diffusion.reverse_freeze import (
    FREEZABLE_REVERSE_MODES,
    require_reachable_freeze,
    validate_freeze_from_acceleration,
)

pytestmark = pytest.mark.unit

B, C, H, W = 1, 2, 32, 32
START = 4
_LEVEL = 10.0


class _StepValued(torch.nn.Module):
    """Predicts the constant ``t + 1`` everywhere, so each call's estimate is distinct."""

    def __init__(self) -> None:
        super().__init__()
        self.kspace_process = KSpaceUndersamplingProcess(
            num_timesteps=8,
            base_acceleration=1.0,
            max_acceleration=4.0,
            center_fraction=0.08,
            train_identity_rung=True,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, **_kw: object) -> torch.Tensor:
        return torch.full_like(x, float(t[0]) + 1.0)


_MODE_KWARGS = {
    "reveal_refine_dc": {"refine_alpha": 0.5},
    "support_ordered_dc": {"support_radius": 2},
    "replace_freeze_dc_t0": {},
    "replace_freeze_dc": {},
}


def _sample(mode: str, freeze: float | None = None):
    model = _StepValued()
    sampler = PhysicsInformedColdDiffusion(
        model=model,
        num_timesteps=8,
        max_acceleration=4.0,
        center_fraction=0.08,
        dc_method="hard",
        reverse_mode=mode,
        kspace_log_scaled=False,
        freeze_from_acceleration=freeze,
        **_MODE_KWARGS[mode],
    )
    mask = model.kspace_process.mask_at(START, (H, W)).reshape(1, 1, H, W)
    out = sampler.sample(_LEVEL * torch.ones(B, C, H, W) * mask, mask, start_timestep=START)
    return out, sampler


def _start_acceleration() -> float:
    return float(schedule_accelerator(_StepValued().kspace_process).get_acceleration_factor(START))


@pytest.mark.parametrize("mode", ["additive", "replace_freeze_dc", "single_call_dc"])
def test_the_key_under_a_write_once_mode_raises(mode: str) -> None:
    with pytest.raises(ValueError, match="only read by"):
        validate_freeze_from_acceleration(mode, 32)


@pytest.mark.parametrize("bad", [1.0, 0.5, float("inf"), float("nan"), True, "32"])
def test_a_threshold_that_is_not_a_finite_number_above_one_raises(bad: object) -> None:
    with pytest.raises(ValueError):
        validate_freeze_from_acceleration("reveal_refine_dc", bad)


def test_absent_resolves_to_none_and_a_number_to_float() -> None:
    assert validate_freeze_from_acceleration("additive", None) is None
    assert validate_freeze_from_acceleration("support_ordered_dc", 32) == 32.0


@pytest.mark.parametrize("mode", sorted(FREEZABLE_REVERSE_MODES))
def test_at_the_threshold_a_revisiting_mode_runs_replace_freeze_dc(mode: str) -> None:
    reference, _ = _sample("replace_freeze_dc")
    plain, plain_sampler = _sample(mode)
    frozen, sampler = _sample(mode, freeze=_start_acceleration())
    assert not plain_sampler.last_frozen
    assert sampler.last_frozen and sampler.reverse_stats["frozen"]
    assert sampler.reverse_stats["reverse_mode"] == mode
    assert not torch.equal(plain, reference), "the stand-in must separate the loops"
    assert torch.equal(frozen, reference)


@pytest.mark.parametrize("mode", sorted(FREEZABLE_REVERSE_MODES))
def test_below_the_threshold_the_mode_runs_unchanged(mode: str) -> None:
    top = 4.0  # the stand-in ladder's max_acceleration; the start rung sits below it
    assert _start_acceleration() < top
    plain, _ = _sample(mode)
    below, sampler = _sample(mode, freeze=top)
    assert not sampler.last_frozen
    assert torch.equal(below, plain)


def test_a_threshold_above_the_ladder_raises() -> None:
    """PLANTED: a threshold no rung reaches left the knob inert without a word."""
    with pytest.raises(ValueError, match="above the ladder's largest acceleration"):
        _sample("reveal_refine_dc", freeze=4.5)


def test_a_failed_call_does_not_report_the_previous_freeze() -> None:
    _, sampler = _sample("reveal_refine_dc", freeze=_start_acceleration())
    assert sampler.last_frozen
    with pytest.raises(ValueError, match="outside the meaningful reverse range"):
        sampler.sample(torch.zeros(B, C, H, W), None, start_timestep=99)
    assert not sampler.reverse_stats["frozen"]


def _generator(**kw):
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    return KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        dc_method="hard",
        kspace_log_scaled=True,
        reverse_sampling_mode="reveal_refine_dc",
        reverse_refine_alpha=0.5,
        **kw,
    )


def test_the_generator_resolves_the_key_and_refuses_an_unreachable_one() -> None:
    top = float(_generator().kspace_process.max_accel)
    assert _generator(reverse_freeze_from_acceleration=top)._freeze_from_acceleration == top
    with pytest.raises(ValueError, match="above the ladder's largest acceleration"):
        _generator(reverse_freeze_from_acceleration=top * 10)


@pytest.mark.parametrize(
    ("mode", "value", "code"),
    [
        ("single_call_dc", 8.0, "unread"),
        ("reveal_refine_dc", "8", "not_number"),
        ("reveal_refine_dc", 1.0, "out_of_range"),
    ],
)
def test_each_refusal_names_its_check(mode, value, code) -> None:
    from spectramr.models.diffusion.reverse_freeze import FreezeThresholdError

    with pytest.raises(FreezeThresholdError) as info:
        validate_freeze_from_acceleration(mode, value)
    assert info.value.code == code


def test_an_unreachable_threshold_names_its_check() -> None:
    from spectramr.models.diffusion.reverse_freeze import FreezeThresholdError

    with pytest.raises(FreezeThresholdError) as info:
        require_reachable_freeze(64.0, 32.0)
    assert info.value.code == "unreachable"

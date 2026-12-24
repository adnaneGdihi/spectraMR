"""Characterisation goldens for ``kspace_process`` ahead of its split (wave 4).

They pin today's forward masks and degraded k-space for three process configurations,
and the output of ``PhysicsInformedColdDiffusion.sample`` through every reverse mode, on
a deterministic stub denoiser. Regenerate with ``SPECTRAMR_REGEN_GOLDEN=1`` only for an
intended behaviour change.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.data_consistency import NoiseAdaptiveDataConsistency
from spectramr.models.diffusion.kspace_process import (
    VALID_REVERSE_MODES,
    KSpaceUndersamplingProcess,
)
from tests.fixtures.golden_compare import check_golden, golden_mismatch, mask_bits, tensor_digest
from tests.unit.models.diffusion._sampler_over_process import sampler_over

H = W = 32
T = 8

#: Three ladders the cohorts use: the default variable-density family, the stepped
#: equispaced ladder of the exp-11 sampler tests, and the nested phase-encode ladder of
#: the ``kspace_filling`` arms (``_reverse_phantom.process``).
PROCESSES: dict[str, dict] = {
    "variable_density": {"max_acceleration": 8.0, "center_fraction": 0.08},
    "equispaced_step": {
        "max_acceleration": 16.0,
        "base_acceleration": 2.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.04,
        "mask_type": "equispaced",
        "schedule_type": "step",
        "schedule_kwargs": {"acceleration_range": [2.0, 4.0, 8.0, 16.0]},
    },
    "density_nested_pe": {
        "max_acceleration": 8.0,
        "center_fraction": 0.08,
        "mask_type": "density_nested",
        "mask_direction": "phase",
        "phase_encode_axis": -2,
        "enforce_nested": True,
        "train_identity_rung": True,
    },
}

#: The knob each reverse mode requires; every other mode is refused it.
MODE_KNOBS = {
    "reveal_refine_dc": {"refine_alpha": 0.5},
    "support_ordered_dc": {"support_radius": 2},
}


def _process(name: str) -> KSpaceUndersamplingProcess:
    return KSpaceUndersamplingProcess(num_timesteps=T, seed=42, **PROCESSES[name])


def _kspace(seed: int = 0, coils: int = 2) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2, 2 * coils, H, W, generator=gen)


def _forward_record(name: str) -> dict:
    process = _process(name)
    x = _kspace()
    record: dict = {"mask_at": {str(t): mask_bits(process.mask_at(t, (H, W))) for t in range(T)}}
    for t in (0, T // 2, T - 1):
        torch.manual_seed(0)
        x_t, masks = process.q_sample(x, torch.full((2,), t, dtype=torch.long))
        record[f"q_sample_t{t}"] = {"x_t": tensor_digest(x_t), "masks": mask_bits(masks)}
    return record


@pytest.mark.parametrize("name", sorted(PROCESSES))
def test_forward_masks_and_degraded_kspace_match_the_golden(name: str) -> None:
    check_golden(f"kspace_process/forward_{name}.json", _forward_record(name))


class _Denoiser(torch.nn.Module):
    """Deterministic, input- and t-dependent stand-in that carries the forward process."""

    def __init__(self, process: KSpaceUndersamplingProcess) -> None:
        super().__init__()
        self.kspace_process = process
        self.calls = 0
        self.inputs: list[float] = []

    def forward(self, x: torch.Tensor, t: torch.Tensor, **_kw) -> torch.Tensor:
        self.calls += 1
        self.inputs.append(float(x.detach().double().abs().sum()))
        scale = 1.0 + 0.01 * t.to(x.dtype).view(-1, 1, 1, 1)
        return 0.9 * x * scale + 0.001 * t.to(x.dtype).view(-1, 1, 1, 1)


def _sample_record(mode: str, dc_method: str = "hard", **extra) -> dict:
    process = _process("density_nested_pe").eval()
    model = _Denoiser(process).eval()
    if dc_method != "hard":
        model.dc_layer = NoiseAdaptiveDataConsistency()  # what a soft dc_method delegates to
    sampler = sampler_over(
        model,
        num_timesteps=T,
        dc_method=dc_method,
        sampling_steps=6,
        reverse_mode=mode,
        reverse_clip_ratio=1.3,
        kspace_log_scaled=False,
        **MODE_KNOBS.get(mode, {}),
        **extra,
    )
    full = _kspace(seed=1)
    _, mask = process.q_sample(full, torch.full((2,), T - 2, dtype=torch.long))
    measurement = full * mask
    torch.manual_seed(0)
    out = sampler.sample(measurement, mask, start_timestep=T - 2)
    return {
        "output": tensor_digest(out),
        "model_calls": model.calls,
        # The trajectory, not only its end: two loops can agree on the output under hard DC.
        "model_input_abs_sums": model.inputs,
        "schedule": list(sampler.last_schedule),
        "frozen": bool(sampler.last_frozen),
    }


@pytest.mark.parametrize("mode", sorted(VALID_REVERSE_MODES))
def test_every_reverse_mode_samples_the_golden_output(mode: str) -> None:
    check_golden(f"kspace_process/sample_{mode}.json", _sample_record(mode))


def test_the_frozen_reverse_loop_samples_the_golden_output() -> None:
    """A revisiting mode at or above ``freeze_from_acceleration`` runs the frozen loop."""
    record = _sample_record("reveal_refine_dc", freeze_from_acceleration=2.0)
    assert record["frozen"], (
        "the freeze threshold sits below the head rung, so the call must freeze"
    )
    check_golden("kspace_process/sample_reveal_refine_dc_frozen.json", record)


def test_soft_dc_separates_replace_freeze_dc_from_replace_freeze() -> None:
    """Under hard DC the two loops are equal by construction (the ``_dc`` docstring says
    so), so the per-mode goldens cannot tell them apart; a soft DC does."""
    soft = _sample_record("replace_freeze_dc", dc_method="soft", dc_weight=0.5)
    assert soft["output"] != _sample_record("replace_freeze")["output"]
    check_golden("kspace_process/sample_replace_freeze_dc_soft.json", soft)


def test_the_per_mode_goldens_are_pairwise_distinct() -> None:
    """A split that wires one mode to another's loop must change some golden.

    ``replace_freeze`` and ``replace_freeze_dc`` are the one pair equal by construction under
    hard DC; the soft-DC golden above separates them.
    """
    records = {m: _sample_record(m) for m in sorted(VALID_REVERSE_MODES)}
    equal = [
        (a, b)
        for i, a in enumerate(records)
        for b in list(records)[i + 1 :]
        if records[a] == records[b]
    ]
    assert equal == [("replace_freeze", "replace_freeze_dc")]


def test_the_goldens_go_red_on_a_changed_output() -> None:
    """Rule 15: a one-bin change of the mask and a 1e-3 change of x_t are both caught."""
    record = _forward_record("variable_density")
    bits = record["mask_at"]["3"]["hex"]
    record["mask_at"]["3"]["hex"] = bits[:-1] + ("0" if bits[-1] != "0" else "1")
    assert golden_mismatch("kspace_process/forward_variable_density.json", record)
    sample = _sample_record("additive")
    sample["output"]["abs_sum"] *= 1.0001
    assert golden_mismatch("kspace_process/sample_additive.json", sample)

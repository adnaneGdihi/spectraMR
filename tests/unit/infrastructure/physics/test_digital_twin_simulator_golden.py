"""Characterisation golden: the digital twin's native stages and primitives.

Pins ``DigitalTwinSimulator.forward`` / ``degrade_at`` / ``at_severity`` with one native
stage enabled at a time, plus module-level ``simulate_*`` primitives, on a seeded 16x16
complex input, so the split of ``digital_twin_simulator`` reproduces every output. The
registry axes are already pinned by ``scripts/ci/check_degradation_golden.py``. Floats
are compared with ``assert_close`` because the cluster CPU lane runs other SIMD paths.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, regenerating

GOLDEN = GOLDEN_ROOT / "digital_twin" / "outputs.pt"
H = W = 16
SNR_DB = 30.0
SEED = 0
DWELL_S = 1e-5
# One twin per native stage, every other stage off; "noise" is the receiver noise alone.
STAGES = (
    "motion",
    "b0",
    "b1",
    "undersampling",
    "gibbs",
    "chemical_shift",
    "eddy_current",
    "spike_noise",
    "rf_zipper",
    "rf_crosstalk",
    "b0_distortion",
    "gradient_nonlinearity",
    "magic_angle",
    "noise",
)
MOTION_TYPES = ("rigid", "periodic", "random_shot", "elastic")
CORRUPTION_FACTORS = (0.37, 1.0)


def _clean(batch: int = 1, channels: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    re = torch.randn(batch, channels, H, W, generator=g)
    im = torch.randn(batch, channels, H, W, generator=g)
    return torch.complex(re, im)


def _twin(stage: str | None, **overrides):
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    flags = {f"enable_{s}": False for s in STAGES if s != "noise"}
    if stage not in (None, "noise"):
        flags[f"enable_{stage}"] = True
    if stage == "undersampling":
        flags.update(mask_axis="phase", phase_encode_axis=-1, acceleration=4.0)
    if stage == "chemical_shift":
        # The knob is an offset in Hz; the recorded fat shift is 3 pixels on this readout.
        flags.update(b0_dwell_time=DWELL_S, chemical_shift_hz=3.0 / (W * DWELL_S))
    flags.update(overrides)
    return DigitalTwinSimulator(im_size=(H, W), **flags)


def _seeded(fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        return fn()


def _cases() -> dict[str, torch.Tensor]:
    from spectramr.infrastructure.physics.digital_twin import (
        fields,
        kspace_phase,
        motion,
        rf_interference,
        undersampling,
    )
    from spectramr.infrastructure.physics.fft_ops import fft2c

    x = _clean()
    k = fft2c(x)
    out: dict[str, torch.Tensor] = {}
    for stage in STAGES:
        twin = _twin(stage)
        for cf in CORRUPTION_FACTORS:
            y, _marker, _clean_joint = twin(
                x, snr_target=SNR_DB, corruption_factor=cf, degradation_only=True, seed=SEED
            )
            out[f"forward|{stage}|cf{cf}"] = y
    for motion_type in MOTION_TYPES:
        y, _, _ = _twin("motion", motion_type=motion_type)(
            x, snr_target=SNR_DB, degradation_only=True, seed=SEED
        )
        out[f"forward|motion_{motion_type}|cf1.0"] = y
    joint = _twin(None, enable_motion=True, enable_b0=True, enable_b1=True)
    for t in (0, 4, 10):
        out[f"degrade_at|motion_b0_b1|t{t}of10"] = joint.degrade_at(
            x, t, 10, snr_target=SNR_DB, seed=SEED
        )
    with joint.at_severity(2.0):
        out["at_severity2|motion_b0_b1"] = joint(
            x, snr_target=SNR_DB, degradation_only=True, seed=SEED
        )[0]
    corrupted, marker, joint_clean = _twin(None, enable_b1=True)(x, snr_target=SNR_DB, seed=SEED)
    out["forward_markers|b1|corrupted"] = corrupted
    out["forward_markers|b1|marker_prior"] = marker
    out["forward_markers|b1|joint_clean"] = joint_clean
    out["simulate_b0_inhomogeneity"] = _seeded(lambda: fields.simulate_b0_inhomogeneity(k, (H, W)))
    out["simulate_b1_bias_field"] = _seeded(lambda: fields.simulate_b1_bias_field(x, (H, W)))
    out["simulate_undersampling"] = _seeded(lambda: undersampling.simulate_undersampling(k, 4.0, line_dim=-1))
    out["simulate_gibbs_ringing"] = kspace_phase.simulate_gibbs_ringing(k, 0.75)
    out["simulate_chemical_shift"] = kspace_phase.simulate_chemical_shift(k, (H, W), shift_pixels=2.0)
    out["simulate_eddy_current"] = _seeded(lambda: kspace_phase.simulate_eddy_current(k, 0.2))
    out["simulate_spike_noise"] = _seeded(lambda: rf_interference.simulate_spike_noise(k, 0.05))
    out["simulate_rigid_motion_kspace"] = motion.simulate_rigid_motion_kspace(
        k, 2.0, 0.05, generator=torch.Generator().manual_seed(SEED)
    )
    out["simulate_rf_zipper"] = _seeded(lambda: rf_interference.simulate_rf_zipper(k))
    return {name: t.detach().clone().contiguous() for name, t in out.items()}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def expected() -> dict[str, torch.Tensor]:
    if regenerating():
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_cases(), GOLDEN)
        pytest.skip(f"regenerated {GOLDEN}")
    if not Path(GOLDEN).is_file():
        pytest.fail(f"golden fixture {GOLDEN} is missing. {REGEN_HINT}")
    return torch.load(GOLDEN, weights_only=True)


def _compare(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]) -> list[str]:
    assert sorted(got) == sorted(want), f"case set changed. {REGEN_HINT}"
    drift = []
    for name in want:
        try:
            torch.testing.assert_close(got[name], want[name], rtol=1e-5, atol=1e-6)
        except AssertionError as exc:
            drift.append(f"{name}: {str(exc).splitlines()[0]}")
    return drift


def test_twin_outputs_match_golden(expected) -> None:
    drift = _compare(_cases(), expected)
    assert not drift, f"twin outputs drifted: {drift}. {REGEN_HINT}"


def test_golden_comparison_can_fail(expected, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 15: a perturbed Gibbs truncation must turn the comparison red."""
    from spectramr.infrastructure.physics.digital_twin import kspace_phase

    original = kspace_phase.simulate_gibbs_ringing
    monkeypatch.setattr(
        kspace_phase,
        "simulate_gibbs_ringing",
        lambda k, truncation_fraction=0.85: original(k, truncation_fraction * 0.9),
    )
    drift = _compare(_cases(), expected)
    assert any(name.startswith("simulate_gibbs_ringing") for name in drift), drift

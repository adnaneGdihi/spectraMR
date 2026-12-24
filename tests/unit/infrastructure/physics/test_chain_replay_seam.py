"""The seam between a spectramr_io DegradationChain and the torch DigitalTwinSimulator.

The chain's own behaviour (validation, draws, emitted block) is tested in spectramr_io; what stays
here is what only spectraMR can see: the registry's declared identities and the simulator replay.
"""

from __future__ import annotations

import pytest
import torch
from spectramr_io.degradation_chain import ChainLink, DegradationChain

from spectramr.infrastructure.physics.chain_fitter import apply_chain
from spectramr.infrastructure.physics.degradations import is_identity_at_theta_zero


def _chain() -> DegradationChain:
    return DegradationChain([ChainLink("complex_gaussian", 0.4), ChainLink("t2star_blur", 0.25)])


@pytest.mark.parametrize("axis", ["t2star_blur", "resolution_snr", "cartesian_undersamp"])
def test_declared_identity_axes_are_honest_at_theta_zero(axis):
    assert is_identity_at_theta_zero(axis), f"{axis} no longer declares identity-at-0"
    x = torch.rand(1, 1, 32, 32)
    out = apply_chain(DegradationChain([ChainLink(axis, 0.0)]), x, seed=3)
    assert torch.allclose(out, x.abs(), atol=1e-4)


def test_complex_gaussian_has_a_declared_nonzero_floor():
    assert not is_identity_at_theta_zero("complex_gaussian")


def test_emitted_block_silences_a_native_stage_the_consumer_enables():
    """A stage the fit never saw (here B1) must not replay at full strength."""
    from spectramr.config.schemas.physics import DigitalTwinConfig
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    vol = torch.zeros(1, 1, 32, 32)
    vol[0, 0, 8:24, 8:24] = 1.0
    # t2star_blur is deterministic, so torch and Rust replays are comparable pixelwise.
    chain = DegradationChain([ChainLink("t2star_blur", 0.5)])
    cfg = DigitalTwinConfig(**{**chain.to_digital_twin_config(), "enable_b1": True})
    sim = DigitalTwinSimulator.from_config(cfg, (32, 32))
    replayed, _markers, clean = sim(vol.to(torch.complex64), degradation_only=True, seed=0)
    fitted = apply_chain(chain, clean, seed=0)
    assert ((replayed.abs() - fitted).norm() / fitted.norm()).item() < 1e-3


def test_replay_at_theta_zero_reproduces_the_chain_not_more():
    """Pixels, at the one theta where a pixel comparison is well-posed.

    The spy test below asserts the (axis, theta) pairs the simulator dispatches,
    which cannot see anything the NATIVE pipeline adds around them. At theta = 0
    both sides must be near-identity, so any residual is exactly what the emitted
    block contributes on its own — and before the noise pin that was 0.169 relative
    L2 against the chain's own 0.0087, a 19x unfitted term hiding in plain sight.

    A structured phantom, never torch.rand: with no dominant edge the cohort's
    sharpness attribute moves the wrong way under noise (see the cohort README).
    """
    from spectramr.config.schemas.physics import DigitalTwinConfig
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    vol = torch.zeros(1, 1, 32, 32)
    vol[0, 0, 4:28, 4:28] = 0.4
    vol[0, 0, 10:22, 10:22] = 1.0
    vol = vol.to(torch.complex64)

    chain = DegradationChain(
        [ChainLink(a, 0.0) for a in ("complex_gaussian", "resolution_snr", "rigid_motion")]
    )
    sim = DigitalTwinSimulator.from_config(
        DigitalTwinConfig(**chain.to_digital_twin_config()), (32, 32)
    )
    torch.manual_seed(0)
    replayed, _markers, clean = sim(vol, degradation_only=True)

    def _rel(a, b):
        return (
            torch.linalg.vector_norm(a.abs() - b.abs()) / torch.linalg.vector_norm(b.abs())
        ).item()

    assert _rel(replayed, clean) == pytest.approx(
        _rel(apply_chain(chain, vol, seed=0), vol), abs=5e-3
    )


def test_emitted_config_pins_theta_in_the_real_simulator(monkeypatch):
    """The F1 claim: a degenerate range holds theta at ANY corruption factor.

    Asserts the ``(axis, theta)`` pairs the simulator actually dispatches, not
    pixels. A pixel comparison against ``chain.apply()`` would compare two different
    computations -- the simulator's forward pass also embeds fiducial markers and
    runs its native pipeline -- and would fail for the wrong reason.

    Without this test the calibration artifact is an unverified claim: a degenerate
    range that silently tracked ``cf`` would still produce a plausible image.
    """
    from spectramr.infrastructure.physics.degradations import registry as dte
    from spectramr.infrastructure.physics.digital_twin import simulator

    real_apply = dte.apply_degradation  # capture BEFORE patching
    chain = _chain()
    cfg = chain.to_digital_twin_config()

    seen: list[tuple[str, float]] = []

    def _spy(name, x, theta, seed=0, **kw):
        seen.append((name, round(float(theta), 6)))
        return real_apply(name, x, theta, seed=seed, **kw)

    monkeypatch.setattr(dte, "apply_degradation", _spy)

    sim = simulator.DigitalTwinSimulator(
        im_size=(32, 32),
        progressive_degradations=cfg["progressive_degradations"],
        degradation_ranges=cfg["degradation_ranges"],
    )

    for cf in (0.0, 0.5, 1.0):
        seen.clear()
        sim.forward(
            torch.rand(1, 1, 32, 32),
            corruption_factor=cf,
            degradation_only=True,
            seed=11,
        )
        assert seen == [("complex_gaussian", 0.4), ("t2star_blur", 0.25)], (
            f"at cf={cf} the simulator dispatched {seen}; the degenerate range did "
            "not pin theta, so an emitted calibration would not replay"
        )

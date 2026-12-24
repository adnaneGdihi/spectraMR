"""The production path: the generator resolves ``sense_combined_unet`` and its bridge reads the flag."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.blocks.attention_domains import complex_to_interleaved
from spectramr.models.generators import sense_combined_backbone as scb
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator

H = 16
SEAT = {
    "backbone": {"type": "sense_combined_unet"},
    "force_pure_kspace": False,
    "condition_with_smaps": False,
    "kspace_geometry_planes": [],
    "acceleration_type": "density_nested",
    "mask_direction": "phase",
    "phase_encode_axis": -1,
    "max_acceleration": 4.0,
    "center_fraction": 0.25,
}


def _rung(gen: KSpaceColdDiffusionGenerator, t: int) -> torch.Tensor:
    steps = torch.tensor([t])
    return gen.kspace_process.cascade_batch_masks(steps, (H, H), torch.device("cpu"))[:, :1].float()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _generator(**extra) -> KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    kwargs = {
        "in_channels": 8,
        "out_channels": 8,
        "base_channels": 8,
        "num_layers": 2,
        "attention_type": "none",
        "timesteps": 8,
        "sampling_steps": 8,
        "dc_method": "hard",
        "kspace_log_scaled": False,
        **SEAT,
        **extra,
    }
    return KSpaceColdDiffusionGenerator(**kwargs).eval()


def _full(coils: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved fully sampled k-space and complex maps referenced to coil 0."""
    g = torch.Generator().manual_seed(0)
    images = torch.randn(1, coils, H, H, dtype=torch.complex64, generator=g)
    maps = torch.randn(1, coils, H, H, dtype=torch.complex64, generator=g)
    return complex_to_interleaved(fft2c(images)), maps * torch.exp(-1j * torch.angle(maps[:, :1]))


def _kspace_problem(
    coils: int, t: int = 3, gen=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full, maps = _full(coils)
    mask = _rung(gen or _generator(), t)
    return full * mask, mask, maps


def _tree(gen: torch.nn.Module) -> list[tuple[str, tuple[int, ...]]]:
    return [(n, tuple(p.shape)) for n, p in gen.named_parameters()]


def test_the_generator_resolves_the_backbone_and_its_flag() -> None:
    gen = _generator()
    assert isinstance(gen.backbone.backbone, scb.SenseCombinedBackbone)
    assert gen.backbone.coil_agnostic is True
    assert gen.backbone.channel_adapter is None
    assert gen.mechanism_record["coil_agnostic"] is True
    assert gen.mechanism_record["generator"]["backbone_reads_coil_maps"] is True


@pytest.mark.parametrize("coils", [4, 8, 15])
@pytest.mark.parametrize(
    "dc",
    [
        {"dc_method": "hard"},
        {
            "dc_method": "whitened_guard",
            "dc_guard_radius": 3.0,
            "dc_noise_sigma_source": "whitened",
        },
    ],
)
def test_the_generator_runs_every_coil_count_with_one_tree(coils: int, dc: dict) -> None:
    gen = _generator(**dc)
    tree = _tree(gen)
    measured, mask, maps = _kspace_problem(coils)
    with torch.no_grad():
        out = gen(
            measured,
            timesteps=torch.tensor([3]),
            mask=mask,
            smaps=maps,
            kspace_measured=measured,
            measurement_noise_sigma=torch.ones(1),
        )
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == measured.shape  # every coil kept: no truncation to the built 8 channels
    assert _tree(gen) == tree and gen.backbone.channel_adapter is None
    assert not gen.sense_projection_bypassed


def test_hard_dc_pins_the_measured_lines_of_every_coil() -> None:
    gen = _generator()
    measured, mask, maps = _kspace_problem(15)
    with torch.no_grad():
        out = gen(
            measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps, kspace_measured=measured
        )
    torch.testing.assert_close(out * mask, measured)


def test_the_sense_projector_is_idempotent_on_the_backbone_output() -> None:
    gen = _generator()
    measured, mask, maps = _kspace_problem(4)
    with torch.no_grad():
        gen(measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps, kspace_measured=measured)
    raw = gen.last_backbone_output
    assert _rel(gen.last_backbone_projected, raw) < 1e-4


def test_the_inner_network_receives_the_timestep_and_horizon(monkeypatch) -> None:
    gen = _generator()
    seen: dict = {}
    inner = gen.backbone.backbone.inner
    real = inner.forward

    def spy(x, timesteps=None, **kw):
        seen.update(kw, timesteps=timesteps)
        return real(x, timesteps, **kw)

    monkeypatch.setattr(inner, "forward", spy)
    measured, mask, maps = _kspace_problem(4)
    with torch.no_grad():
        gen(measured, timesteps=torch.tensor([3]), mask=mask, smaps=maps, kspace_measured=measured)
    assert seen["max_timesteps"] == float(gen.num_timesteps)
    assert int(seen["timesteps"]) == 3 and "timestep_scale" in seen


@pytest.mark.parametrize("coils", [4, 15])
def test_sample_runs_on_a_coil_count_other_than_the_built_one(coils: int) -> None:
    gen = _generator()
    measured, mask, maps = _kspace_problem(coils, t=gen.num_timesteps - 1, gen=gen)
    with torch.no_grad():
        out = gen.sample(
            measurement=measured,
            mask=mask.expand(1, 2 * coils, H, H).contiguous(),
            smaps=maps,
            inference_timesteps=2,
        )
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == measured.shape


def test_a_fixed_width_backbone_still_refuses_another_coil_count() -> None:
    """PLANTED: without the capability, the bridge's width contract raises."""
    gen = _generator(backbone={"type": "complex_unet"})
    measured, mask, _maps = _kspace_problem(3, gen=_generator())
    with pytest.raises(ValueError, match="built for"):
        gen(measured, timesteps=torch.tensor([3]), mask=mask, kspace_measured=measured)


def test_an_unspecified_attention_builds_no_width_pinned_bridge_attention() -> None:
    gen = KSpaceColdDiffusionGenerator(
        in_channels=8,
        out_channels=8,
        base_channels=8,
        num_layers=2,
        timesteps=8,
        dc_method="hard",
        kspace_log_scaled=False,
        **SEAT,
    )
    assert gen.backbone.phase_safe_attention_record["built"] is False
    with pytest.raises(ValueError, match="no attention seam"):
        _generator(attention_type="self")


@pytest.mark.parametrize("coils", [3, 15])
def test_a_log_scaled_bridge_decompresses_every_coil(coils: int) -> None:
    """PLANTED: the fixed-width slice decompresses only input_channels // 2 = 4 coils."""
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    bridge = _generator(kspace_log_scaled=True).backbone
    g = torch.Generator().manual_seed(2)
    k = torch.randn(1, coils, H, H, dtype=torch.complex64, generator=g)
    torch.testing.assert_close(
        bridge._linear_kspace(compress_kspace_log(k)), k, rtol=1e-4, atol=1e-4
    )

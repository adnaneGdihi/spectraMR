"""score_mri: required knobs, the no-grad sampling contract, and k-space out = F S x_hat."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.diffusion.score_sde.sde import VESDE
from spectramr.models.diffusion.score_sde.ve_parameterization import SCORE_MRI_TIME_SCALE
from spectramr.models.generators.backbone_capabilities import backbone_capabilities
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.score_mri_backbone import (
    SCORE_MRI_KNOBS,
    ScoreMRIBackbone,
    score_mri_knob_defects,
)

pytestmark = pytest.mark.unit

_C, _N = 4, 16
KNOBS = {
    "score_mri_sigma_min": 0.01,
    "score_mri_sigma_max": 5.0,
    "score_mri_num_steps": 30,
    "score_mri_snr": 0.16,
    "score_mri_corrector_steps": 1,
    "score_mri_dc_weight": 1.0,
    "score_mri_seed": 42,
    "score_mri_channel_mult": [1, 2],
}


class _Oracle(nn.Module):
    """The noise predictor whose denoiser ``x_t - sigma * net`` is ``x_star``: a point mass."""

    def __init__(self, x_star: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("x_star", x_star)
        self.sde = VESDE(KNOBS["score_mri_sigma_min"], KNOBS["score_mri_sigma_max"])

    def forward(self, x_in: torch.Tensor, t_scaled: torch.Tensor) -> torch.Tensor:
        sigma = self.sde.sigma(t_scaled / SCORE_MRI_TIME_SCALE).view(-1, 1, 1, 1)
        x_t = x_in * torch.sqrt(1.0 + sigma**2)
        return (x_t - self.x_star.expand_as(x_t)) / sigma


def _problem() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(2, _C, _N, _N, dtype=torch.complex64, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = torch.zeros(2, 1, _N, _N)
    mask[..., ::2] = 1
    mask[..., 6:10] = 1
    x_star = torch.randn(2, 2, _N, _N, generator=g)
    return x_star, maps, mask


def _full_kspace(x: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    k = MulticoilEIOperator(maps, None, where="test").forward(x)
    return torch.stack([k.real, k.imag], dim=2).flatten(1, 2)


def _backbone(x_star: torch.Tensor, *, log: bool, **knobs) -> ScoreMRIBackbone:
    return ScoreMRIBackbone(
        2 * _C,
        kspace_log_scaled=log,
        width=8,
        time_dim=32,
        knobs={**KNOBS, **knobs},
        network=_Oracle(x_star),
    )


@pytest.mark.parametrize("knob", SCORE_MRI_KNOBS)
def test_each_missing_knob_raises(knob: str) -> None:
    knobs = {k: v for k, v in KNOBS.items() if k != knob}
    assert any(knob in d and "required" in d for d in score_mri_knob_defects(knobs))
    with pytest.raises(ValueError, match=knob):
        _backbone(torch.zeros(1, 2, 4, 4), log=False, **{knob: None})


@pytest.mark.parametrize(
    ("knob", "value"),
    [
        ("score_mri_sigma_min", 0.0),
        ("score_mri_sigma_max", float("inf")),
        ("score_mri_sigma_max", 0.005),
        ("score_mri_num_steps", 0),
        ("score_mri_num_steps", 2.5),
        ("score_mri_snr", -1.0),
        ("score_mri_corrector_steps", -1),
        ("score_mri_dc_weight", 1.5),
        ("score_mri_seed", True),
        ("score_mri_channel_mult", []),
        ("score_mri_channel_mult", [2]),
        ("score_mri_channel_mult", [1, 0]),
    ],
)
def test_each_illegal_knob_raises(knob: str, value) -> None:
    assert score_mri_knob_defects({**KNOBS, knob: value})
    with pytest.raises(ValueError, match="score_mri"):
        _backbone(torch.zeros(1, 2, 4, 4), log=False, **{knob: value})


def test_the_declared_score_mri_seat_has_no_defect() -> None:
    seat = {"backbone": {"type": "score_mri"}, "force_pure_kspace": True}
    assert backbone_kwargs_defects(seat) == []


def test_forward_samples_only_without_grad_and_needs_mask_and_maps() -> None:
    x_star, maps, mask = _problem()
    model = _backbone(x_star, log=False)
    field = _full_kspace(x_star, maps) * mask.repeat_interleave(2 * _C, dim=1)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no_grad"):
        model(field, mask=mask, smaps=maps)
    with torch.no_grad():
        with pytest.raises(ValueError, match="`mask`"):
            model(field, smaps=maps)
        with pytest.raises(ValueError, match="`smaps`"):
            model(field, mask=mask)


@pytest.mark.parametrize("log", [False, True])
def test_an_oracle_prior_returns_f_s_x_star(log: bool) -> None:
    x_star, maps, mask = _problem()
    full = _full_kspace(x_star, maps)
    measured = full * mask.repeat_interleave(2 * _C, dim=1)
    field = compress_kspace_log(measured, channel_dim=1) if log else measured
    with torch.no_grad():
        out = _backbone(x_star, log=log)(field, torch.tensor([3, 3]), mask=mask, smaps=maps)
    assert out.shape == (2, 2 * _C, _N, _N)
    linear = decompress_kspace_log(out, channel_dim=1) if log else out
    assert float((linear - full).norm() / full.norm()) < 1e-3


def test_the_same_seed_gives_the_same_sample() -> None:
    x_star, maps, mask = _problem()
    model = _backbone(torch.zeros_like(x_star), log=False, score_mri_num_steps=3)
    field = _full_kspace(x_star, maps) * mask.repeat_interleave(2 * _C, dim=1)
    with torch.no_grad():
        assert torch.equal(model(field, mask=mask, smaps=maps), model(field, mask=mask, smaps=maps))


def test_every_tensor_is_made_on_the_input_device() -> None:
    """Under a meta default device, a tensor made without ``device=`` lands on meta and fails."""
    x_star, maps, mask = _problem()
    model = _backbone(x_star, log=True, score_mri_num_steps=3)
    field = compress_kspace_log(_full_kspace(x_star, maps), channel_dim=1)
    with torch.no_grad(), torch.device("meta"):
        out = model(field, mask=mask, smaps=maps)
    assert out.device.type == "cpu" and torch.isfinite(out).all()


def test_clean_image_is_the_sense_adjoint_of_the_decompressed_target() -> None:
    _, maps, _ = _problem()
    target = compress_kspace_log(torch.randn(2, 2 * _C, _N, _N), channel_dim=1)
    model = _backbone(torch.zeros(2, 2, _N, _N), log=True)
    linear = decompress_kspace_log(target, channel_dim=1)
    coils = torch.complex(linear[:, 0::2], linear[:, 1::2])
    expected = (ifft2c(coils) * maps.conj()).sum(1, keepdim=True)
    got = model.clean_image(target, maps)
    assert torch.allclose(got, torch.cat([expected.real, expected.imag], dim=1), atol=1e-5)


def test_the_registry_network_reads_the_time() -> None:
    """A network that ignored ``t`` would make every noise level the same denoiser."""
    model = ScoreMRIBackbone(
        2 * _C, kspace_log_scaled=False, width=8, time_dim=32, knobs=KNOBS
    ).eval()
    assert type(model.net).__name__ == "UNet" and model.net.config.time_dim == 32
    torch.manual_seed(0)
    x = torch.randn(1, 2, _N, _N)
    with torch.no_grad():
        a = model.net(x, torch.tensor([10.0]))
        b = model.net(x, torch.tensor([900.0]))
    assert not torch.allclose(a, b, atol=1e-4)


def test_the_mechanism_record_stamps_every_knob() -> None:
    record = _backbone(torch.zeros(1, 2, 4, 4), log=False).mechanism_record
    for key, value in KNOBS.items():
        assert record[key] == value
    assert record["network_width"] == 8 and record["network_time_dim"] == 32
    assert record["timestep"] == "ignored (rung read from mask)"
    assert record["parameterization"].startswith("noise_skip")
    assert record["results_defined_at"].startswith("validation.loader.chunk_size: 1")
    deviations = " ".join(record["deviations"])
    for fact in ("magnitude", "Algorithm 3", "378", "corrector then predictor", "NCSN++"):
        assert fact in deviations
    assert backbone_capabilities("score_mri").trains_by_score_matching
    assert not ScoreMRIBackbone.exposes_pre_dc

"""The production chain measures ``kspace_scale`` on the full input, before any mask (I1).

Built through ``build_transform_chain`` from the cohort's own arms, so a swap of the
two appends in ``_append_kspace_norm_and_physics`` is seen, which the arithmetic in
``tests/physics/test_kspace_normalization_timing.py`` never could. Every kspace_filling
arm masks in the strategy (its chain's physics slot is a no-op), so the planted
violation installs a line mask in that slot and then swaps the order.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from spectramr.config.settings import TrainingSettings
import spectramr.data.plane as tio
from spectramr.data.chain import chain_steps, physics_stage
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import STAGE_TABLE, build_transform_chain
from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform
from spectramr.infrastructure.physics.fft_ops import fft2c

pytestmark = pytest.mark.usefixtures("plane_draws")


ROOT = Path(__file__).resolve().parents[4] / "experiments" / "inprogress" / "kspace_filling"
ARMS = {
    "c0": ROOT / "relaunch_c0" / "experiment_11_c0.yaml",
    "c5_noise_units": ROOT / "phase5_transformers" / "experiment_11_c5.yaml",
    "coil_agnostic": ROOT / "coil_agnostic" / "experiment_11_c0_coil_agnostic.yaml",
}
KEYS = ("input", "target", "heldout_a", "heldout_b")
COILS, N = 4, 256


def _config(arm: str) -> TransformChainConfig:
    return chain_config_from_settings(TrainingSettings.from_yaml(str(ARMS[arm])))


def _subject() -> tio.Subject:
    """Four fully sampled repetitions of one 4-coil slice, interleaved ``(2C, H, W, 1)``."""
    gen = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6).float() * (1 + 0.3 * xx)
    images = {}
    for i, key in enumerate(KEYS):
        coils = torch.stack([disc * torch.exp(1j * c * (xx + 0.1 * i)) for c in range(COILS)])
        noise = 0.01 * torch.randn(COILS, N, N, 2, generator=gen)
        k = fft2c(coils.to(torch.complex64)) + torch.complex(noise[..., 0], noise[..., 1])
        inter = torch.empty(2 * COILS, N, N, 1)
        inter[0::2, ..., 0], inter[1::2, ..., 0] = k.real, k.imag
        images[key] = tio.ScalarImage(tensor=inter)
    return tio.Subject(**images, kspace_scale=torch.tensor(1.0), kspace_normalized=False)


def _split_at_normaliser(chain: tio.Compose):
    steps = list(chain.transforms)
    at = next(i for i, t in enumerate(steps) if isinstance(t, KSpaceNormalizationTransform))
    return steps[:at], steps[at]


def _empty_lines(x: torch.Tensor) -> int:
    """Phase-encode lines (rows or columns) that carry no sample on any channel."""
    support = x.abs().sum(dim=(0, -1)) > 0
    return int((~support.any(dim=1)).sum() + (~support.any(dim=0)).sum())


def _check_order(chain: tio.Compose) -> None:
    """Scale measured on the unmasked input, then one divide applied to every key."""
    head, normaliser = _split_at_normaliser(chain)
    handed = _subject()
    for step in head:  # what the normaliser is handed
        handed = step(handed)
    seen = {key: handed[key].data.clone() for key in KEYS}
    out = chain(_subject())
    assert _empty_lines(seen["input"]) == 0, (
        "a transform ahead of KSpaceNormalizationTransform removed acquired lines: "
        "the scale would be measured on a masked input"
    )
    scale = torch.as_tensor(out["kspace_scale"])
    expected = normaliser.spec.compute_scale(seen["input"], channel_dim=0, reference="input")
    torch.testing.assert_close(scale, expected, rtol=1e-4, atol=0.0)
    for key in KEYS:
        normed, _ = normaliser.spec.normalize(
            seen[key], scale=scale, channel_dim=0, reference="input"
        )
        # A mask downstream of the normaliser zeroes samples; every kept one carries the divide.
        kept = out[key].data != 0
        torch.testing.assert_close(out[key].data[kept], normed[kept], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("arm", sorted(ARMS))
@pytest.mark.parametrize("which", ["train", "val"])
def test_the_production_chain_scales_every_key_by_the_full_input_scale(arm, which) -> None:
    chain = build_transform_chain(_config(arm), which)
    _check_order(chain)


@pytest.mark.parametrize("arm", sorted(ARMS))
@pytest.mark.parametrize("which", ["train", "val"])
def test_a_mask_in_the_physics_slot_runs_after_the_scale(masking_physics, arm, which) -> None:
    """The cohort's physics slot is a no-op, so a real mask there is what makes a swap visible."""
    chain = build_transform_chain(_config(arm), which)
    _check_order(chain)
    assert _empty_lines(chain(_subject())["input"].data) > 0, "the planted mask did not run"


def test_the_c0_scale_is_the_raw_input_scale() -> None:
    """C0 has nothing ahead of the normaliser that touches k-space values."""
    cfg = _config("c0")
    chain = build_transform_chain(cfg, "val")
    _, normaliser = _split_at_normaliser(chain)
    raw = _subject()["input"].data.clone()
    out = chain(_subject())
    torch.testing.assert_close(
        torch.as_tensor(out["kspace_scale"]),
        normaliser.spec.compute_scale(raw, channel_dim=0, reference="input"),
        rtol=1e-4,
        atol=0.0,
    )


class _LineMask(tio.Transform):
    """Keep every fourth phase-encode column of ``input``: a stand-in physics transform."""

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        mask = torch.zeros(N)
        mask[::4] = 1.0
        subject["input"].set_data(subject["input"].data * mask.view(1, 1, N, 1))
        return subject


_PRODUCTION_APPEND = chain_steps._append_kspace_norm_and_physics


def _swapped(transforms: list, config: TransformChainConfig) -> None:
    """The planted violation: the physics transform first, then the normaliser."""
    transforms.append(physics_stage._build_physics_transform(config))
    _PRODUCTION_APPEND(transforms, config)
    transforms.pop()  # the production helper appended physics again after the normaliser


@pytest.fixture
def masking_physics(monkeypatch):
    monkeypatch.setattr(
        physics_stage, "_build_physics_transform", lambda cfg: _LineMask()
    )


def _swapped_table() -> tuple:
    """The production table with its normalise-then-mask row running :func:`_swapped`."""
    # The table holds the step callable, so patching the module attribute would plant nothing.
    rows = [s.name for s in STAGE_TABLE if s.step is _PRODUCTION_APPEND]
    assert rows == ["kspace_normalize_then_mask"], rows
    return tuple(
        replace(s, step=_swapped) if s.step is _PRODUCTION_APPEND else s for s in STAGE_TABLE
    )


@pytest.mark.parametrize("which", ["train", "val"])
def test_planted_normalising_a_masked_input_is_caught(masking_physics, which) -> None:
    chain = build_transform_chain(_config("c0"), which, table=_swapped_table())
    with pytest.raises(AssertionError, match="removed acquired lines"):
        _check_order(chain)

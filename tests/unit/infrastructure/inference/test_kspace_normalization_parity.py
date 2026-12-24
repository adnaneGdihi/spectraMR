"""Inference must normalize k-space exactly the way training did (issue #572).

A model trained on k-space that was percentile-divided and ``log1p``-compressed
sees a *different distribution* at inference if the inference path divides by a
different percentile, measures the scale in a different domain, or skips the
log compression entirely. The prediction is then decoded with the wrong inverse.

The training-side normalizer is ``KSpaceNormalizationTransform``, driven by
``data.kspace_percentile`` / ``data.log_scaling`` / ``data.kspace_scale_domain``.
The inference strategies used to read an unrelated block
(``data.normalization_kwargs``, a k-space magnitude percentile defaulting to
0.99) and never applied ``log_scaling`` at all.

See ``docs/kspace_normalization_ssot.rst``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from spectramr.data.normalization.kspace_robust import (
    normalize_kspace_robust,
)
from spectramr.data.normalization.kspace_scale import kspace_image_domain_scale
from spectramr.infrastructure.physics.fft_ops import fft2c

# The exp_11 kspace_filling attention-shootout settings.
ARM_DATA_CFG = {
    "normalize_kspace": True,
    "kspace_percentile": 0.95,
    "log_scaling": True,
    "kspace_scale_domain": "image",
    # Predict measures on the input, so the arm declares the reference training measured.
    "kspace_scale_reference": "input",
    # Legacy IMAGE-normalization block. Inert for training; the inference
    # strategies used to key off it. Left set to a DIFFERENT percentile on
    # purpose so a regression to the old resolver is visible.
    "normalization_kwargs": {"percentile": 0.99, "clamp": False},
}


def _multicoil_kspace(batch: int = 1, coils: int = 4, hw: int = 32) -> torch.Tensor:
    """(B, 2C, H, W) real-interleaved k-space with a realistic DC spike."""
    torch.manual_seed(0)
    img = torch.zeros(batch, coils, hw, hw, dtype=torch.complex64)
    img[:, :, hw // 4 : 3 * hw // 4, hw // 4 : 3 * hw // 4] = 1.0
    img = img + 0.02 * torch.randn(batch, coils, hw, hw, dtype=torch.complex64)
    k = fft2c(img.reshape(-1, hw, hw)).reshape(batch, coils, hw, hw)
    out = torch.empty(batch, coils * 2, hw, hw)
    out[:, 0::2] = k.real
    out[:, 1::2] = k.imag
    return out


def _training_normalization(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exactly what KSpaceNormalizationTransform applies for ARM_DATA_CFG."""
    scale = kspace_image_domain_scale(x[0], percentile=0.95, channel_dim=0)
    normed, _ = normalize_kspace_robust(x, scale=scale, log_scaling=True, channel_dim=1)
    return normed, scale


class _IdentityModel(nn.Module):
    def forward(self, x, *a, **k):  # pragma: no cover - never invoked here
        return x


#: ARM_DATA_CFG in the nested ``data.processing`` spelling the run config carries.
ARM_PROCESSING = {
    "enable_kspace_normalization": True,
    "kspace_percentile": 0.95,
    "enable_log_scaling": True,
    "kspace_scale_domain": "image",
    "kspace_scale_reference": "input",
    "normalization_kwargs": {"percentile": 0.99, "clamp": False},
}


def _cold_data(**overrides) -> dict:
    from spectramr.config.schemas.data.processing import DataProcessingConfigSchema

    processing = DataProcessingConfigSchema(**{**ARM_PROCESSING, **overrides}).model_dump()
    return {"dataset_type": "kspace", "coils": {"processing_mode": "none"}, "processing": processing}


def _cold_strategy(data: dict | None = None, units: str = "none"):
    """``units`` other than ``none`` is a noise-unit network, where a measured scale cancels."""
    from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
        ColdDiffusionInferenceStrategy,
    )

    return ColdDiffusionInferenceStrategy(
        model=_IdentityModel(),
        device=torch.device("cpu"),
        config={
            "data": data or _cold_data(),
            "model": {"model_kwargs": {"network_kspace_units": units}},
        },
    )


def test_cold_diffusion_resolves_the_spec_training_used():
    """Percentile 0.95, image domain and log1p: the training knobs, not normalization_kwargs."""
    spec = _cold_strategy().kspace_norm
    assert (spec.enabled, spec.percentile, spec.log_scaling, spec.scale_domain) == (
        True,
        0.95,
        True,
        "image",
    )


def test_cold_diffusion_does_not_normalize_the_loader_input_a_second_time(monkeypatch):
    """The loader-normalized input reaches the model bit for bit; nothing normalizes it again."""
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

    x = _multicoil_kspace()
    normed, scale = _training_normalization(x)
    calls = []
    monkeypatch.setattr(KSpaceNormalizationSpec, "normalize", lambda *a, **k: calls.append(1))

    got = _cold_strategy().preprocess_input(normed.clone(), kspace_scale=scale.reshape(1))

    assert torch.equal(got, normed) and calls == []


def test_cold_diffusion_round_trip_recovers_physical_kspace():
    """Denormalizing the network's output must undo BOTH the log and the scale."""
    strategy = _cold_strategy()
    x = _multicoil_kspace()
    normed, scale = _training_normalization(x)

    strategy.preprocess_input(normed.clone(), kspace_scale=scale.reshape(1))
    restored = strategy.denormalize_kspace(normed)

    assert torch.allclose(
        restored, x, rtol=1e-3, atol=1e-4 * x.abs().max()
    ), "output inversion does not return to the physical k-space scale"


def test_scale_uses_all_coils_not_just_the_first():
    """The magnitude must come from the SSOT, not ``x[:, 0]**2 + x[:, 1]**2``.

    The old cold-diffusion path read channels 0 and 1 only — the FIRST coil's
    real/imag — so an 8-channel 4-coil arm derived its entire scale from one
    coil. Scaling the other coils must therefore move the scale.
    """
    spec = _cold_strategy().kspace_norm
    x = _multicoil_kspace(coils=4)

    boosted = x.clone()
    boosted[:, 2:] *= 8.0  # leave coil 0 (channels 0,1) untouched

    s_ref = spec.compute_scale(x, channel_dim=1, reference="input")
    s_boost = spec.compute_scale(boosted, channel_dim=1, reference="input")

    assert not torch.allclose(
        s_ref, s_boost, rtol=1e-3
    ), "scale ignored every coil but the first"


def test_no_normalization_when_flag_is_off():
    """``enable_kspace_normalization: false`` leaves the tensor and the output untouched."""
    data = _cold_data(enable_kspace_normalization=False, normalization_kwargs={})
    strategy = _cold_strategy(data)
    x = _multicoil_kspace()
    assert torch.equal(strategy.preprocess_input(x.clone()), x)
    assert torch.equal(strategy.denormalize_kspace(x), x)


@pytest.mark.parametrize("domain", ["kspace", "image"])
def test_diffusion_strategy_round_trip(domain):
    """The same parity contract holds for DiffusionInferenceStrategy."""
    from spectramr.infrastructure.inference.diffusion_inference_strategy import (
        DiffusionInferenceStrategy,
    )

    strategy = DiffusionInferenceStrategy(
        model=_IdentityModel(),
        device=torch.device("cpu"),
        config={"data": _cold_data(kspace_scale_domain=domain)},
    )
    x = _multicoil_kspace()

    normed, scale = strategy.kspace_norm.normalize(x, channel_dim=1, reference="input")
    restored = strategy.kspace_norm.denormalize(normed, scale, channel_dim=1)

    assert torch.allclose(restored, x, rtol=1e-3, atol=1e-4 * x.abs().max())


def test_spec_reads_training_knobs_not_the_legacy_block():
    """The resolver must key off kspace_percentile, never normalization_kwargs."""
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

    spec = KSpaceNormalizationSpec.from_data_config(ARM_DATA_CFG)
    assert spec.enabled is True
    assert spec.percentile == 0.95  # NOT normalization_kwargs' 0.99
    assert spec.log_scaling is True
    assert spec.scale_domain == "image"


def test_spec_rejects_unknown_scale_domain():
    """Closed set — a typo must raise, not silently pick a domain."""
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

    with pytest.raises(ValueError, match="scale_domain"):
        KSpaceNormalizationSpec.from_data_config(
            dict(ARM_DATA_CFG, kspace_scale_domain="parseval")
        )


def test_the_inverse_takes_each_row_its_own_loader_scale_in_any_chunking():
    """Rows of one batch carry their own scale; chunking the batch does not change the inverse."""
    strategy = _cold_strategy()
    volume = _multicoil_kspace(batch=4)
    volume[2:] *= 5.0
    scales = torch.stack(
        [strategy.kspace_norm.compute_scale(v, channel_dim=0, reference="input") for v in volume]
    ).reshape(-1)
    normed = torch.cat(
        [strategy.kspace_norm.normalize(v[None], scale=s, channel_dim=1, reference="input")[0]
         for v, s in zip(volume, scales, strict=True)]
    )

    strategy.preprocess_input(normed, kspace_scale=scales)
    full = strategy.denormalize_kspace(normed)
    for size in (1, 2):
        parts = []
        for i in range(0, 4, size):
            strategy.preprocess_input(normed[i : i + size], kspace_scale=scales[i : i + size])
            parts.append(strategy.denormalize_kspace(normed[i : i + size]))
        torch.testing.assert_close(torch.cat(parts), full)
    assert torch.allclose(full, volume, rtol=1e-3, atol=1e-4 * volume.abs().max())


@pytest.mark.parametrize("units", ["none", "noise_log1p"])
def test_an_unsupplied_loader_scale_is_refused(units):
    """The strategy never measures a scale of its own, on any network or scale domain."""
    with pytest.raises(ValueError, match="pass the batch's kspace_scale"):
        _cold_strategy(units=units).preprocess_input(_multicoil_kspace())


_COHORT = Path(__file__).resolve().parents[4] / "experiments" / "inprogress" / "kspace_filling"


@pytest.mark.parametrize(
    "arm",
    [
        "relaunch_c0/experiment_11_c0.yaml",
        "coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
        "phase5_transformers/experiment_11_c5.yaml",
    ],
)
def test_a_cohort_arm_inverts_with_the_spec_its_loader_normalized_with(arm):
    """The strategy's spec, read off the dumped run config, is the val chain's."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
        ColdDiffusionInferenceStrategy,
    )

    settings = TrainingSettings.from_yaml(str(_COHORT / arm))
    strategy = ColdDiffusionInferenceStrategy(
        model=_IdentityModel(), device=torch.device("cpu"), config=settings.model_dump()
    )
    assert strategy.kspace_norm == chain_config_from_settings(settings).normalization.kspace

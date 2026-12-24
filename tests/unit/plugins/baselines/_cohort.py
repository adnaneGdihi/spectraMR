"""The cohort reference arm's ladder and a stub-adapter strategy, shared by the strategy tests."""

from __future__ import annotations

import functools
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from spectramr_baselines.strategy import UpstreamProcessStrategy

from spectramr.config.schemas.training.scoring_ladder import ScoringLadderConfigSchema
from spectramr.core.metrics.computer import create_validation_metrics_computer
from spectramr.data.acquired_support import (
    ACQUIRED_SUPPORT_KEY,
    acquired_pe_support,
    support_volume,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.utils.metric_views import MetricViews
from tests.utils.m4raw_rss_oracle import reference_coils, rss_combine

_ROOT = Path(__file__).resolve().parents[4]
_ARMS = _ROOT / "experiments" / "inprogress" / "kspace_filling"
REFERENCE_ARM = _ARMS / "attention_shootout" / "experiment_11_attention_none.yaml"
FDB_ARM = _ARMS / "baseline_fdb.yaml"
CDIFFMR_ARM = _ARMS / "baseline_cdiffmr.yaml"
SHEN_ARM = _ARMS / "baseline_shen2024.yaml"


@functools.cache
def _reference() -> dict[str, Any]:
    return yaml.safe_load(REFERENCE_ARM.read_text())


def scoring_ladder_yaml(support: str = "band") -> dict[str, Any]:
    """``training.scoring_ladder`` as the baseline arms write it, from the reference arm."""
    ref = _reference()
    return {
        "undersampling": dict(ref["undersampling"]),
        "timesteps": ref["training"]["diffusion"]["timesteps"],
        "support": support,
    }


def scoring_ladder(support: str = "band") -> ScoringLadderConfigSchema:
    """``training.scoring_ladder`` as the settings schema hands it to the strategy."""
    return ScoringLadderConfigSchema.model_validate(scoring_ladder_yaml(support))


def ladder_config(
    *,
    acquired_pe_lines: int | dict[str, int] = 256,
    levels: list[float] | None = None,
    ladder: Any = "default",
    **extra: Any,
) -> SimpleNamespace:
    """A config carrying only what :func:`build_scoring_ladder` and validation read."""
    return SimpleNamespace(
        training=SimpleNamespace(
            output_dir=None,
            scoring_ladder=scoring_ladder() if ladder == "default" else ladder,
        ),
        data=SimpleNamespace(
            acquisition=SimpleNamespace(phase_encode_axis=-1, acquired_pe_lines=acquired_pe_lines)
        ),
        validation=SimpleNamespace(cascade=SimpleNamespace(levels=levels)),
        losses=None,
        **extra,
    )


SIZE = 256
METRICS = ["robust_mri_psnr", "clinical_ssim", "hfen", "mae"]
#: Two contrasts with M4Raw's band widths, offset differently in the plane.
BANDS = {"T1": (30, 225), "FLAIR": (27, 225)}
#: The same widths placed far off the midpoint, as an ISMRMRD header may place them.
OFF_CENTRE = {"T1": (58, 253), "FLAIR": (20, 218)}


class Spy(torch.nn.Module):
    """Returns the zero-filled measurement it is handed, recording the mask per level."""

    UPSTREAM_LOSS_FAMILY = "l1"
    VALIDATION_MASK_SOURCE = "cohort_ladder"

    def training_accelerations(self):
        return ()

    def __init__(self, refuse: bool = False) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.masks: dict[float, torch.Tensor] = {}
        self.refuse = refuse

    def training_loss(self, x_0, batch=None):
        return x_0.mean()

    def validation_sample(
        self, input_batch, target_batch, batch=None, *, mask, acceleration, slice_keys=None
    ):
        self.slice_keys = slice_keys
        if self.refuse:
            raise NotImplementedError("planted refusal")
        self.masks[acceleration] = mask
        z = ifft2c(fft2c(torch.complex(input_batch[:, :1], input_batch[:, 1:])) * mask)
        return torch.cat([z.real, z.imag], dim=1)


def multicoil(seed: int = 0, bands: dict[str, tuple[int, int]] = BANDS) -> torch.Tensor:
    """``(2, 4, H, W)`` complex k-space, each slice zero outside its contrast's band."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
    anatomy = ((xx**2 / 0.6 + yy**2 / 0.8) < 1).float() * (1 + 0.3 * torch.sin(9 * xx))
    centres = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    maps = torch.stack(
        [
            torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) * torch.exp(1j * (a * xx + b * yy))
            for a, b in centres
        ]
    )
    image = (anatomy * maps)[None].repeat(2, 1, 1, 1)
    image = image + 0.01 * torch.complex(
        torch.randn(image.shape, generator=g), torch.randn(image.shape, generator=g)
    )
    kspace = fft2c(image)
    for row, (lo, hi) in enumerate(bands.values()):
        kspace[row, ..., :lo] = 0
        kspace[row, ..., hi:] = 0
    return kspace


def baseline_input(kspace: torch.Tensor) -> torch.Tensor:
    """What the baseline arms' loader delivers: RSS-combined k-space, ``[B, 2, H, W]``."""
    combined = torch.stack(
        [rss_combine(k, reference_coils([k]))[0] for k in kspace.split(1)]
    )
    return torch.stack([combined.real, combined.imag], dim=1)


def batch_fields(kspace: torch.Tensor, bands: dict[str, tuple[int, int]] = BANDS) -> dict:
    """The fields the dataset publishes beside the RSS input: contrast, file and support."""
    return {
        "contrast": list(bands),
        "file_id": [f"2022_{c}01" for c in bands],
        ACQUIRED_SUPPORT_KEY: torch.stack(
            [
                support_volume(acquired_pe_support(kspace[i : i + 1], -1), (SIZE, SIZE), -1)
                for i in range(kspace.shape[0])
            ]
        ),
    }


def make_strategy(
    adapter: torch.nn.Module,
    monkeypatch: pytest.MonkeyPatch,
    bands: dict[str, tuple[int, int]] = BANDS,
    **config: Any,
) -> UpstreamProcessStrategy:
    strategy = UpstreamProcessStrategy.__new__(UpstreamProcessStrategy)
    strategy.config = ladder_config(
        acquired_pe_lines={c: hi - lo for c, (lo, hi) in bands.items()}, **config
    )
    strategy.env = SimpleNamespace(generator=adapter)
    strategy.device = torch.device("cpu")
    strategy._ensure_image_domain_target = lambda x: torch.cat(
        [
            ifft2c(torch.complex(x[:, :1], x[:, 1:])).real,
            ifft2c(torch.complex(x[:, :1], x[:, 1:])).imag,
        ],
        1,
    )
    strategy._metric_transform_views = lambda pred, target, cfg: MetricViews(
        torch.complex(pred[:, :1], pred[:, 1:]).abs(),
        torch.complex(target[:, :1], target[:, 1:]).abs(),
    )
    computer = create_validation_metrics_computer(METRICS)
    monkeypatch.setattr(
        type(strategy), "validation_metrics_computer", property(lambda self: computer)
    )
    strategy._bind_scoring_ladder()
    return strategy


def validate(
    strategy: UpstreamProcessStrategy,
    kspace: torch.Tensor,
    bands: dict[str, tuple[int, int]] = BANDS,
) -> dict[str, float]:
    measured = baseline_input(kspace)
    return strategy.validation_step(
        measured, measured.clone(), batch_data=batch_fields(kspace, bands)
    )

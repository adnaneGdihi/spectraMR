"""Pure helpers that merge, drop and convert the diffusion strategy's validation metrics."""

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.mixins.validation_targets import TARGET_SUFFIXES
from spectramr.infrastructure.training.utils.coil_scoring_basis import to_raw_basis

logger = logging.getLogger(__name__)


def describe_nonfinite_prediction(hr_fakes: torch.Tensor) -> str | None:
    """Describe a sampler output carrying non-finite values, else ``None``.

    A diverged sampler does not raise, so it slips past
    ``_generate_validation_prediction``'s ``except`` untouched and first becomes
    visible as a solid-black PNG many frames later — by which point
    ``MetricsTracker._normalize_images`` has mapped NaN, constant output and a
    tiny dynamic range onto one indistinguishable artifact. This names the
    condition while the producing path is still on the stack.

    Predictions on the cold-diffusion arms are **k-space**, so a single
    non-finite entry spreads across the entire image through the IFFT: 1 bad
    value out of 500k blacks out every sample in the batch. That is why the
    count matters and why "8/8 samples black" does not imply eight independent
    failures.

    Returns:
        A ready-to-log WARNING message, or ``None`` when every value is finite.
    """
    finite_mask = torch.isfinite(hr_fakes)
    if bool(finite_mask.all()):
        return None

    n_bad = int(hr_fakes.numel() - int(finite_mask.sum().item()))
    finite_vals = hr_fakes[finite_mask]
    if finite_vals.numel():
        extent = (
            f"finite magnitude range [{finite_vals.abs().min().item():.6g}, "
            f"{finite_vals.abs().max().item():.6g}]"
        )
    else:
        extent = "no finite values at all"
    return (
        f"[DiffusionValidation] Sampler returned {n_bad}/{hr_fakes.numel()} "
        f"non-finite value(s) (shape={list(hr_fakes.shape)}, {extent}). On a "
        f"k-space arm a single one propagates to the whole image through the "
        f"IFFT and renders as a solid-black validation PNG. The saved 'fake' "
        f"images for this step are a RENDER OF A DIVERGED SAMPLE, not a "
        f"reconstruction."
    )


def drop_unmeasured_band_metrics(
    metrics: Mapping[str, float], names: Iterable[str]
) -> dict[str, float]:
    """``metrics`` without the measurement-aware names and their ``zf`` variants.

    Those metrics score the unmeasured band against the measured one. Under a
    fully-sampled mask (the t=0 probe) there is no unmeasured band, so every one
    of them is ``nan`` by construction and its column would be ``nan`` in every
    row. The per-target copies ``all_other_reps`` pools (``TARGET_SUFFIXES``) go with them.
    """
    bare = set(names)
    out = {}
    for key, value in metrics.items():
        base = key.removeprefix("val_").removeprefix("zf_delta_").removeprefix("zf_")
        for suffix in TARGET_SUFFIXES:
            base = base.removesuffix(suffix)
        if base not in bare:
            out[key] = value
    return out


def merge_metric_passes(
    context_free: Mapping[str, float], measurement_aware: Mapping[str, float]
) -> dict[str, float]:
    """Merge validation's two metric passes, with ONE owner per key.

    The context-free pass runs every configured spec; a metric declaring
    ``needs=("mask",)`` has no context there, so its value is structurally
    ``nan``. The measurement-aware pass computes those same names WITH the
    context. Whichever dict is applied last therefore decides whether the column
    carries a measurement or a hole -- and until 2026-09-16 it was the
    context-free one, which is why an arm that listed those names got a column of
    NaNs instead of a number.

    Direction, not merely order (non-negotiable 17): the measurement-aware pass
    owns every key it returns.

    Module-level, not a ``@staticmethod``, on purpose. ``_compute_validation_metrics``
    is driven in tests through a ``MagicMock`` host, which auto-stubs any method
    reached through ``self`` -- so as a method this returned a ``MagicMock``, the
    write-back iterated nothing, and the whole validation metric set vanished
    silently. A pure function of its two arguments belongs outside the class
    anyway, and this way the tests exercise the real merge.
    """
    return {**context_free, **measurement_aware}


def member_to_metric_kspace(
    member: torch.Tensor,
    unwhitener: torch.Tensor | None,
    denom_scale: torch.Tensor,
    decompress: bool,
    device: Any,
) -> torch.Tensor:
    """One ensemble member on the prediction's seams: decompress, raw coil basis, ``denom_scale``.

    Module-level so a ``MagicMock`` host still runs it.
    """
    from spectramr.data.normalization.kspace_log import decompress_kspace_log

    m = member.to(device)
    if decompress:
        m = decompress_kspace_log(m, channel_dim=1)
    return to_raw_basis(m, unwhitener) * denom_scale


def _maps_in_input_layout(maps: torch.Tensor, real_input: bool) -> torch.Tensor:
    """Complex maps interleaved for a real model input, real maps made complex for a complex one."""
    if real_input and torch.is_complex(maps):
        interleaved = torch.view_as_real(maps).permute(0, 1, 4, 2, 3)
        return interleaved.reshape(maps.shape[0], -1, *maps.shape[2:])
    if not real_input and not torch.is_complex(maps):
        return torch.complex(maps, torch.zeros_like(maps))
    return maps


def unmeasured_change_ratio(
    pred: torch.Tensor,
    x_t: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    acquired: torch.Tensor | None = None,
) -> torch.Tensor:
    """``‖(x̂ - x_t)·(1-M_t)·A‖ / ‖target·(1-M_t)·A‖`` as a 0-dim device tensor.

    The identity-collapse statistic of a k-space filler: its measured bins equal the
    input by construction, so only the unmeasured acquirable bins can show a copy.
    ~0 when the prediction copies ``x_t`` there, ~1 for an independent prediction.
    ``acquired`` is the ``[B, 1, H, W]`` acquired-line plane; None means every bin.
    """
    region = 1.0 - mask.float()
    if acquired is not None:
        region = region * acquired
    return torch.linalg.vector_norm((pred - x_t) * region) / torch.linalg.vector_norm(
        target * region
    )


def as_validation_prediction(hr_fakes: Any, target_batch: torch.Tensor) -> Any:
    """The generator's return as the prediction tensor, in the target's channels."""
    if isinstance(hr_fakes, tuple):
        hr_fakes = hr_fakes[0]
    if isinstance(hr_fakes, dict):
        hr_fakes = hr_fakes.get("image", hr_fakes.get("kspace", next(iter(hr_fakes.values()))))

    # [FIX] Truncate conditioning channels (e.g. smaps) if the generator returned them
    if hasattr(hr_fakes, "shape") and hasattr(target_batch, "shape"):
        fakes_ch = hr_fakes.shape[1]
        target_ch = target_batch.shape[1]
        if fakes_ch > target_ch:
            logger.debug(
                "Validation prediction has %d channels, but target has %d. Truncating.",
                fakes_ch,
                target_ch,
            )
            hr_fakes = hr_fakes[:, :target_ch]
    return hr_fakes

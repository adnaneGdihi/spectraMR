"""Scoring of the ``val_*_measmaps`` family, split out of ``measured_map_scoring``.

:func:`score_with_measured_maps` scores one rung with the measurement-calibrated maps;
:func:`base_pass_scored_family` / :func:`family_from_base_pass` reuse the primary pass
when the two map sets are equal.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.registry import MetricsRegistry

from .measured_map_scoring import (
    _MAP_READING_TRANSFORM,
    APPLIED_KEY,
    MEASURED_IMAGE_METRICS,
    MEASURED_MAPS_SUFFIX,
    MeasuredMapStash,
)

__all__ = [
    "base_pass_scored_family",
    "family_from_base_pass",
    "measured_map_family",
    "score_with_measured_maps",
]

#: Reference keys only the sampler judge's context reads (``score_sampler`` in the primary pass).
_SAMPLER_REFERENCE_KEYS = (
    "members",
    "mu",
    "residual_free",
    "member_noise_factor",
    "noise_generator",
)


@functools.cache
def _summary_metric(metric_cls: type | None, name: str) -> bool:
    """Whether ``name`` accumulates state per call instead of scoring it (read once per class)."""
    return bool(getattr(MetricsRegistry.get(name), "summarize", False))


def base_pass_scored_family(
    stash: object,
    base_maps: object,
    computer: Any,
    references: Mapping[str, Any] | None,
    zf_metrics: Iterable[str],
) -> bool:
    """Whether the primary pass already holds this rung's ``_measmaps`` values.

    Under ``calibration_region: guaranteed_core`` the measured maps read the same ACS box
    as the conditioning maps, so they are equal and the family re-scores the primary
    inputs. True only when the maps are equal and every other input is shared: the
    primary pass's extra sampler context is absent, no re-scored metric accumulates
    state (skipping its call would change the state) and no zero-filled metric reads
    phase (the primary zero-filled pass hands it none). Defensive about its arguments,
    because validation is driven in tests through ``MagicMock`` hosts.
    """
    if not isinstance(stash, MeasuredMapStash) or stash.maps is None:
        return False
    maps = stash.maps
    if not isinstance(base_maps, torch.Tensor) or base_maps.shape != maps.shape:
        return False
    if base_maps.dtype != maps.dtype or base_maps.device != maps.device:
        return False
    specs = getattr(getattr(computer, "config", None), "metrics", None)
    if not isinstance(specs, list | tuple):
        return False
    names = {spec.name for spec in specs if spec.enabled}
    if names & set(SAMPLER_JUDGE_METRICS) or any(
        k in (references or {}) for k in _SAMPLER_REFERENCE_KEYS
    ):
        return False
    if any(
        _summary_metric(MetricsRegistry._metrics.get(n), n)
        for n in names & set(MEASURED_IMAGE_METRICS)
    ):
        return False
    if any(MetricsRegistry.requires_complex(n) for n in names & set(zf_metrics)):
        return False
    return bool(torch.equal(maps, base_maps))


def family_from_base_pass(
    maps: torch.Tensor,
    transform: str,
    image: Mapping[str, float],
    zf_image: Mapping[str, float] | None,
    aware: Mapping[str, float],
) -> dict[str, float]:
    """The family :func:`score_with_measured_maps` would return, read off the primary pass.

    ``image`` is the primary context-free pass, ``zf_image`` the zero-filled image subset
    (``None`` without a zero-filled baseline) and ``aware`` the primary measurement-aware
    pass. Same keys, in the same order, with the same values.
    """
    out: dict[str, float] = {}
    if transform == _MAP_READING_TRANSFORM:
        out.update(
            {
                f"val_{k}{MEASURED_MAPS_SUFFIX}": v
                for k, v in image.items()
                if k in MEASURED_IMAGE_METRICS
            }
        )
        if zf_image is not None:
            out.update({f"val_zf_{k}{MEASURED_MAPS_SUFFIX}": v for k, v in zf_image.items()})
    out.update({f"val_{k}{MEASURED_MAPS_SUFFIX}": v for k, v in aware.items()})
    out[APPLIED_KEY] = (maps.abs().flatten(1).amax(dim=1) > 0).float().mean()
    return out


def score_with_measured_maps(
    *,
    maps: torch.Tensor,
    transform: str,
    views: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Any],
    measurement_aware: Callable[[torch.Tensor, torch.Tensor], Mapping[str, float]],
    computer: Any,
    pred: torch.Tensor,
    target: torch.Tensor,
    zero_filled: torch.Tensor | None,
    data_range: float,
    zf_metrics: tuple[str, ...],
) -> dict[str, float]:
    """The ``val_*_measmaps`` family for one rung.

    ``views(pred, target, maps)`` is the strategy's metric transform with the
    maps overridden; ``measurement_aware(pred, maps)`` is its trust-functional
    seam. ``data_range`` is the primary family's, reused so the two families sit
    on one axis and differ only through the maps (and no host read is added).
    """
    out: dict[str, float] = {}
    if transform == _MAP_READING_TRANSFORM:
        scored = views(pred, target, maps).compute(
            computer, data_range=data_range, only=MEASURED_IMAGE_METRICS
        )
        out.update({f"val_{k}{MEASURED_MAPS_SUFFIX}": v for k, v in scored.items()})
        if zero_filled is not None:
            zf = views(zero_filled, target, maps).compute(
                computer, data_range=data_range, only=zf_metrics
            )
            out.update({f"val_zf_{k}{MEASURED_MAPS_SUFFIX}": v for k, v in zf.items()})
    aware = measurement_aware(pred, maps)
    out.update({f"val_{k}{MEASURED_MAPS_SUFFIX}": v for k, v in aware.items()})
    # Fraction of slices whose maps carry any energy: a rung with no line inside
    # the ACS window calibrates all-zero maps, and its family is then degenerate
    # (zero images). A device tensor, folded into the one fused host transfer of
    # ``_convert_metrics_to_floats``, so the key set stays rank-independent.
    out[APPLIED_KEY] = (maps.abs().flatten(1).amax(dim=1) > 0).float().mean()
    return out


def measured_map_family(
    host: Any,
    stash: object,
    pred: torch.Tensor,
    target: torch.Tensor,
    zero_filled: torch.Tensor | None,
    computer: Any,
    mask: torch.Tensor | None,
    transform: str,
    data_range: float,
    references: dict[str, torch.Tensor] | None = None,
    image_views: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Any] | None = None,
) -> dict[str, float]:
    """The family for one rung of ``host`` (a ``DiffusionTrainingStrategy``).

    ``references`` (the held-out repetitions) reach the k-space pass unchanged: the judge
    metrics do not read the maps, so they score as in the main family. ``image_views``
    replaces the host's metric transform for the image metrics (``eval_keep_reference:
    full`` scores them against the full-coil reference).

    Module-level so a ``MagicMock`` host, whose stash is never a
    :class:`MeasuredMapStash`, gets ``{}`` rather than an auto-stubbed method's
    return value. ``{}`` also when the arm did not declare the family; the
    applied flag at ``0.0`` with a logged reason when it declared it and the
    rung has one coil.
    """
    if not isinstance(stash, MeasuredMapStash):
        return {}
    if stash.maps is None:
        if not getattr(host, "_measured_maps_skip_logged", False):
            host.logging_service.log_info(
                f"[Validation Metrics] measurement_maps declared but skipped "
                f"({stash.skip_reason}): one coil has no sensitivity profile, so the "
                f"_measmaps family would repeat the primary magnitudes; {APPLIED_KEY}=0."
            )
            host._measured_maps_skip_logged = True
        return {APPLIED_KEY: 0.0}

    def _views(p: torch.Tensor, t: torch.Tensor, maps: torch.Tensor) -> Any:
        if image_views is not None:
            return image_views(p, t, maps)
        return host._metric_transform_views(p, t, host.config.validation, smaps=maps)

    def _aware(p: torch.Tensor, maps: torch.Tensor) -> dict[str, float]:
        if zero_filled is None:
            return {}
        return host._measurement_aware_metrics(
            p, target, zero_filled, computer, mask, smaps=maps, references=references
        )

    return score_with_measured_maps(
        maps=stash.maps,
        transform=transform,
        views=_views,
        measurement_aware=_aware,
        computer=computer,
        pred=pred,
        target=target,
        zero_filled=zero_filled,
        data_range=data_range,
        zf_metrics=host._ZF_BASELINE_METRICS,
    )

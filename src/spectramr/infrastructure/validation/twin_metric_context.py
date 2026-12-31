"""Which context metrics a simulator arm (``data.scanner_twin``) can score (audit, before training).

The shared validation path can fill every field of ``SUPPLIED_FIELDS``, but only from what the batch
carries, and a simulated batch carries what its item kind serves. A metric is accepted here when the
items hold what it needs in the layout it reads; every other one is refused by name, because in the
run it would raise at the first validation batch, or report NaN or a number that describes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.core.metrics.bold_activation import BOLD_FIELDS
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.saturation_regions import (
    FAR_PPM,
    SATURATION_METRICS,
    SERIES_FIELDS,
)

__all__ = ["unserved_by_twin"]

_MEASUREMENT = frozenset({"y_kspace", "mask", "coil_maps"})
#: Kinds that carry coils and lines of several scans, which no metric reads.
_SEVERAL_SCANS = tuple(
    kind
    for kind, row in ITEM_KINDS.items()
    if not row.one_measurement and kind not in ("volume", "series")
)

#: Undefined where every line was sampled.
_SKIPPED_LINES = frozenset(
    {
        "unacquired_bin_nrmse",
        "null_band_energy_deficit",
        "null_band_nrmse_inner",
        "null_band_nrmse_middle",
        "null_band_nrmse_outer",
    }
)
#: Graded on the sampled and the skipped lines of one image's spectrum.
_LINES = _SKIPPED_LINES | {"eta_null", "fabrication_excess", "nse_hall", "acquired_bin_nrmse"}
#: Compared bin by bin, so the output and the target need the same channels.
_SAME_CHANNELS = frozenset({"acquired_bin_nrmse", "unacquired_bin_nrmse"})
_COMBINED = frozenset({"sense_psnr", "sense_ssim"})
#: Compared coil by coil with the measurement alone; the output is not read.
_INPUT_BANDS = frozenset(f"band_input_cross_power_{band}" for band in ("low", "mid", "high"))
_REMAP = "monotone_remap_invariance"
_BOLD = frozenset({"bold_activation_dice", "bold_amplitude_error"})
_SCORED = _LINES | _COMBINED | _INPUT_BANDS | _BOLD | SATURATION_METRICS | {"csoe", "ndcr", _REMAP}


def _scores_itself(config: Any, strategy_cls: type) -> bool:
    from spectramr.infrastructure.training.strategies.multi_param_validation import (
        MultiParameterValidationMixin,
    )

    return (
        issubclass(strategy_cls, MultiParameterValidationMixin)
        and config.data.scanner_twin.item in ("session", "course")
        and config.training.multi_parameter is not None
    )


def _served(item: str) -> frozenset[str]:
    """``MetricContext`` fields an item kind fills in the layout the metrics read."""
    if ITEM_KINDS[item].one_measurement:
        return _MEASUREMENT
    return {"series": frozenset(BOLD_FIELDS), "saturation": frozenset(SERIES_FIELDS)}.get(
        item, frozenset()
    )


def _no_effect(name: str, row: Any) -> str | None:
    """Why the output of a saturation arm does not hold what the metric ``name`` grades."""
    if row.target != "series":
        return f"the images of the scan: the target of this arm is one map ({row.target})"
    if row.scan.kind == "magnetisation_transfer":
        pairs = name == "saturation_mt_ratio_error"
    else:
        offsets = row.scan.offsets_ppm
        if max(map(abs, offsets)) < FAR_PPM:
            return f"a reference image {FAR_PPM:g} ppm or more from water in offsets_ppm"
        near = {v for v in offsets if abs(v) < FAR_PPM}
        pairs = name == "saturation_mt_ratio_error" or any(-v in near for v in near if v > 0)
    return None if pairs else "images on both sides of the water line in offsets_ppm"


def _undersampled(twin: Any) -> bool:
    return any(
        row.acceleration > 1 or (row.draw and row.draw.acceleration)
        for row in twin.scanners.values()
    ) or any(row.acquired_lines is not None for row in twin.protocols.values())


def _refusal(config: Any, name: str) -> str | None:
    """What stands between the metric ``name`` and the items of the arm; None when nothing does."""
    twin, needs = config.data.scanner_twin, MetricsRegistry.needs(name)
    item, coils = twin.item, config.data.domain.output == "kspace"
    model, validation = config.model, config.validation
    if name == _REMAP:
        if coils or item == "phase_contrast":
            return "model_input as image intensities: this arm's model reads k-space or phase"
        if item == "volume":
            return "model_input of a slice: this arm's model reads a volume"
        if validation.per_batch_rows and (validation.loader.batch_size or 1) > 1:
            return (
                "reconstructor per slice: set validation.loader.batch_size: 1 or "
                "validation.per_batch_rows: false"
            )
        return None
    if missing := sorted(set(needs) - _served(item) - {"reconstructor", "model_input"}):
        why = ", ".join(missing)
        if item in _SEVERAL_SCANS and set(missing) & _MEASUREMENT:
            why += " of one scan (the item holds several, and the metric reads one)"
        return why
    if name not in _SCORED:
        if "reconstructor" in needs:
            return "reconstructor of a k-space measurement: this path re-runs the model's input"
        return "the output as coil k-space: the models of this arm return an image"
    if name in _BOLD and twin.functional.echo_times_ms is not None:
        return "a run of one echo time: this one has several (functional.echo_times_ms)"
    if name in SATURATION_METRICS:
        return _no_effect(name, twin.saturation)
    if name in _SKIPPED_LINES and not _undersampled(twin):
        return "mask with skipped lines: every scanner samples its whole matrix"
    if name in _SAME_CHANNELS and coils:
        return "the output and the target in one layout: the target is coil k-space"
    if name in _COMBINED | _INPUT_BANDS and not coils:
        return "coil images in the target: this arm's target is a combined image"
    if name == "ndcr" and not (coils and model.out_channels == 2):
        return "the output as a complex image: a magnitude has no phase to re-measure"
    if name == "csoe" and twin.n_coils < 2:
        return "coil_maps of at least two coils"
    return None


def unserved_by_twin(config: Any, strategy_cls: type, names: Iterable[str]) -> dict[str, str]:
    """``{metric: the missing input}`` of the context metrics ``names`` a simulator arm cannot score.

    Empty for an arm of another ``dataset_type``, whose ``scanner_twin`` block is only defaults.
    ``noise_cov`` is ``noise_covariance_supplied``'s.
    """
    data = getattr(config, "data", None)
    if getattr(data, "dataset_type", None) != "scanner_twin":
        return {}
    wanted = [
        n for n in names
        if MetricsRegistry.needs_context(n) and "noise_cov" not in MetricsRegistry.needs(n)
    ]  # fmt: skip
    if wanted and _scores_itself(config, strategy_cls):
        why = f"any context: {strategy_cls.__name__} scores the maps or the forecast of a session itself"
        return dict.fromkeys(wanted, why)
    refused = {n: _refusal(config, n.lower()) for n in wanted}
    return {n: why for n, why in refused.items() if why is not None}

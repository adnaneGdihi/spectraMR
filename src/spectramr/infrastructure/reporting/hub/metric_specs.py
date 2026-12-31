"""What each test metric is called, its unit, which way is better, and its group.

Base names come from :func:`..style.pretty_label`; this module adds the qualifiers the test
pass puts on a column (``zf_``, ``sense_``, ``band_<quantity>_<low|mid|high>``) and the split
of ``"PSNR (dB)"`` into a label and a unit.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Literal

from spectramr.core.metrics.metric_directions import metric_higher_is_better
from spectramr.infrastructure.reporting.style import pretty_label

Direction = Literal["higher", "lower"]
Family = Literal["quality", "repetition", "band", "null space", "input", "training", "other"]

#: The columns a table opens with, in order; the reader can add any other metric.
HEADLINE: tuple[str, ...] = (
    "sense_psnr",
    "sense_ssim",
    "psnr",
    "ssim",
    "reference_noise_corrected_mse",
    "bias_squared",
    "rep_variance",
    "hfen",
)
_LABELS = {
    "sense_psnr": "SENSE PSNR (dB)",
    "sense_ssim": "SENSE SSIM",
    "robust_mri_psnr": "Robust PSNR (dB)",
    "clinical_ssim": "Clinical SSIM",
    "reference_noise_corrected_mse": "Noise-corrected MSE",
    "corrected_mse": "Corrected MSE",
    "bias_squared": "Bias²",
    "rep_variance": "Repetition variance",
    "nex_equivalent": "Equivalent NEX",
    "null_space_residual": "Coil null-space residual",
    "null_space_residual_fraction": "Coil null-space residual (fraction)",
}
_BAND = re.compile(r"^band_(?P<quantity>.+)_(?P<band>low|mid|high)$")
_WITH_UNIT = re.compile(r"^(?P<label>.+) \((?P<unit>dB|fraction)\)$")
_REPETITION = {
    "bias_squared",
    "rep_variance",
    "reference_noise_corrected_mse",
    "nex_equivalent",
}
_QUALITY = re.compile(r"(psnr|ssim|hfen|mse|mae|lpips|vif|fsim|haarpsi|gmsd)$")


@dataclass(frozen=True)
class MetricSpec:
    """One test metric as the hub shows it; ``direction`` is None when it has no better side."""

    name: str
    label: str
    unit: str | None
    direction: Direction | None
    family: Family


def direction_of(name: str) -> Direction | None:
    try:
        return "higher" if metric_higher_is_better(name) else "lower"
    except (KeyError, ValueError):
        return None


def _words(name: str) -> str:
    text = _LABELS.get(name) or pretty_label(name)
    return text[:1].upper() + text[1:]


def _family(name: str) -> Family:
    if name.startswith("zf_"):
        return "input"
    if name.startswith("band_"):
        return "band"
    if name in _REPETITION:
        return "repetition"
    if name.startswith("null_space"):
        return "null space"
    if name == "loss" or name.endswith("_loss"):
        return "training"
    return "quality" if _QUALITY.search(name) else "other"


def metric_spec(name: str) -> MetricSpec:
    """The spec of a metric column with its ``val_`` prefix already removed."""
    stem, suffix = name, ""
    if name.startswith("zf_"):
        stem, suffix = name[3:], ", zero-filled"
    elif band := _BAND.match(name):
        stem, suffix = band["quantity"], f", {band['band']} band"
    text, unit = _words(stem), None
    if match := _WITH_UNIT.match(text):
        text, unit = match["label"], match["unit"]
    return MetricSpec(name, text + suffix, unit, direction_of(name), _family(name))


def metric_specs(names: Iterable[str]) -> dict[str, dict]:
    """Name -> spec as JSON-ready mappings, for the hub index."""
    return {n: asdict(metric_spec(n)) for n in names}

"""The intensity scale of simulated scans, when ``data.processing`` asks for the one real scans take.

By default a simulated scan is divided by 1.5 times the largest pixel of its zero-filled image. With
``enable_kspace_normalization`` it is divided by the scale the k-space chain gives a measured scan:
a percentile of the coil root-sum-of-squares image of the calibration lines of the input.
"""

from __future__ import annotations

from typing import Any, cast

from spectramr.config.schemas.data.mixed import PAIRED_ROUTE
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_trajectories import steps_ky
from spectramr.data.chain.normalization_plan import NormalizationPlan, dataset_normalization_options
from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.normalization.kspace_scale import MASK_INVARIANT_SCALE_DOMAINS, acs_band_rows
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.data.normalization.strategy import NormalizationStrategy

__all__ = [
    "DEFAULT_SCALE",
    "declares_scale",
    "input_scale_of",
    "mixed_scale_defects",
    "paired_scale_defects",
    "scale_defects",
    "scale_record",
]

#: What a simulated scan is divided by without the option.
DEFAULT_SCALE = "1.5 x maximum of the zero-filled coil-combined input"
OWN_SCALES = "input and target each by the {:g} quantile of their own {}"
#: Field of the resolved scale, and the ``data.processing`` knob that declares it.
_KNOB_OF = {
    "enabled": "enable_kspace_normalization",
    "scale_domain": "kspace_scale_domain",
    "scale_reference": "kspace_scale_reference",
    "percentile": "kspace_percentile",
    "center_fraction": "log_scaling_center_fraction",
    "log_scaling": "enable_log_scaling",
}


def declares_scale(data: Any) -> bool:
    """Whether ``data`` asks for the scale of the k-space chain."""
    return dataset_normalization_options(data.processing)["normalize_kspace"]


def input_scale_of(data: Any) -> KSpaceNormalizationSpec | None:
    """The declared scale; None: the default one."""
    return NormalizationPlan.from_config(data).kspace if declares_scale(data) else None


def scale_record(data: Any) -> dict[str, Any]:
    """The scale of ``data``'s items, for provenance."""
    if (scale := input_scale_of(data)) is None:
        if data.dataset_type == PAIRED_ROUTE:
            image = cast(ImageNormalizationSpec, NormalizationPlan.from_config(data).image)
            return {"definition": OWN_SCALES.format(image.config.percentile, "volume")}
        if data.dataset_type != "scanner_twin":
            return {"definition": None}
        if (pair := data.scanner_twin.target_scan) is None:
            return {"definition": DEFAULT_SCALE}
        return {"definition": OWN_SCALES.format(pair.intensity_quantile, "slice")}
    return {
        "definition": "percentile of the coil root-sum-of-squares image",
        "domain": scale.scale_domain,
        "measured_on": scale.scale_reference,
        "percentile": scale.percentile,
        "center_fraction": scale.center_fraction,
    }


def scale_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for a declared scale this route cannot measure on the input alone."""
    twin, prefix, acquired = data.scanner_twin, "data.processing.", data.acquisition
    axis, lines_along = "data.acquisition.phase_encode_axis", twin.phase_encode_axis
    if acquired is None or acquired.phase_encode_axis is None:  # the scale cannot be resolved
        need = f"{lines_along}, the axis of the simulated lines"
        return [(axis, f"scanner_twin with a k-space scale needs {axis} to be {need}.")]
    scale = NormalizationPlan.from_config(data).kspace
    fraction = cast(float, scale.center_fraction)  # the schema gives it a default
    rows_of = pair(twin.matrix)[0]
    matrix = {name: row.matrix or rows_of for name, row in twin.protocols.items()}
    lines = {name: row.acquired_lines or matrix[name] for name, row in twin.protocols.items()}
    wanted = {
        prefix + "kspace_scale_domain": (
            scale.scale_domain in MASK_INVARIANT_SCALE_DOMAINS,
            f"one of {list(MASK_INVARIANT_SCALE_DOMAINS)}, which no mask changes",
        ),
        prefix + "kspace_scale_reference": (
            scale.scale_reference == "input",
            "'input': a scale read off the target is not known for a new scan",
        ),
        prefix + "data_range": (
            data.processing.data_range is not None,
            "set: a percentile leaves the peak free, so psnr and ssim need the range",
        ),
        axis: (
            acquired.phase_encode_axis == lines_along,
            f"{lines_along}, the axis of the simulated lines",
        ),
        "data.acquisition.acquired_pe_lines": (
            acquired.acquired_pe_lines == lines,
            f"{lines}, the lines each protocol acquires",
        ),
        "data.scanner_twin.item": (
            twin.item == "scan" and data.domain.output.serves_kspace,
            "'scan', with data.domain.output: kspace",
        ),
    }
    out = [
        (key, f"scanner_twin with {prefix}enable_kspace_normalization needs {key} to be {want}.")
        for key, (held, want) in wanted.items()
        if not held
    ]
    rows = acs_band_rows(rows_of, fraction)
    band = rows.stop - rows.start
    for name, row in twin.protocols.items():
        for preset, scanner in twin.scanners.items():
            kept = acs_band_rows(matrix[name], scanner.least_center_fraction, min_lines=0)
            if steps_ky(row) and kept.stop - kept.start >= band:
                continue
            key = f"{prefix}log_scaling_center_fraction"
            out.append(
                (key, f"scanner_twin: {name!r} on {preset!r} does not measure all of the {band} "
                      f"central lines of {key}: {fraction}.")
            )  # fmt: skip
    return out


def mixed_scale_defects(data: Any, real: Any) -> list[tuple[str, str]]:
    """Each knob of a declared scale on which the ``real`` scans of a mixed run differ."""
    if not declares_scale(data):
        return []
    own, other = (
        NormalizationPlan.from_config(data).kspace,
        NormalizationPlan.from_config(real).kspace,
    )
    return [
        (key := f"data.mixed.real.processing.{knob}",
         f"{key} is {getattr(other, name)}, and data.processing.{knob} is {getattr(own, name)}")
        for name, knob in _KNOB_OF.items()
        if getattr(own, name) != getattr(other, name)
    ]  # fmt: skip


def paired_scale_defects(data: Any, real: Any) -> list[tuple[str, str]]:
    """Each option by which measured ``real`` pairs are not scaled as the simulated pairs are."""
    if real.dataset_type != PAIRED_ROUTE:
        return []
    prefix, quantile = "data.mixed.real.processing.", data.scanner_twin.target_scan.intensity_quantile
    image = NormalizationPlan.from_config(real).image
    if image is None or image.config.strategy is not NormalizationStrategy.PERCENTILE:
        wanted = {"normalization_type": (False, "percentile")}
    else:
        wanted = {
            "normalization_kwargs.percentile": (
                image.config.percentile == quantile,
                f"{quantile}, the scanner_twin.target_scan.intensity_quantile",
            ),
            "normalization_kwargs.clamp": (
                not image.config.clamp,
                "false: the simulated images are not clipped",
            ),
        }
    return [
        (prefix + knob, f"{prefix}{knob} must be {want}")
        for knob, (held, want) in wanted.items()
        if not held
    ]

"""Which domain the validation twin corrupts in, and the inputs it refuses there.

The domain is the one the loader serves (``loader_serves_kspace``), never a knob. In the
k-space domain only additive measurement axes are carried to the acquired samples
(``measurement_corruption.corrupt_kspace``); the refusals here name every arm for which
that corruption would not be a corrupted measurement.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.enums import TwinDomain
from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.data.plane_spec.coil_plan import coil_plan_of
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.measurement_corruption import (
    MAGNITUDE_LAYOUT,
    MEASUREMENT_AXES,
    resolve_input_layout,
)
from spectramr.infrastructure.physics.severity_scaling import scalable_axes
from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace

__all__ = ["kspace_twin_blocker", "refuse_layout", "twin_domain", "twin_stages"]


def twin_stages(dt: Any) -> tuple[str, ...]:
    """Every stage a twin built from ``dt`` runs: its scalable axes plus magic angle."""
    stages = [str(axis) for axis in scalable_axes(DigitalTwinSimulator, dt)]
    if getattr(dt, "enable_magic_angle", False):
        stages.append("magic_angle")
    return tuple(stages)


def twin_domain(config: Any) -> TwinDomain:
    """The domain the twin corrupts in: the one the loader serves."""
    return TwinDomain.KSPACE if loader_serves_kspace(config) else TwinDomain.IMAGE


def kspace_twin_blocker(config: Any, dt: Any) -> str | None:
    """Why a twin cannot corrupt this arm's loaded k-space as a measurement, else None."""
    from spectramr.infrastructure.physics.coil_basis import supplies_noise_sigma
    from spectramr.infrastructure.physics.dc_settings import noise_sigma_source
    from spectramr.infrastructure.training.utils.kspace_view import log_scaling_enabled

    stages = twin_stages(dt)
    foreign = [s for s in stages if s not in {str(a) for a in MEASUREMENT_AXES}]
    if foreign:
        return (
            f"the loader serves k-space, and {foreign} are not additive measurement "
            "corruptions; enable only "
            f"{sorted(str(a) for a in MEASUREMENT_AXES)} for a k-space twin"
        )
    if log_scaling_enabled(config):
        return (
            "the loaded k-space is log1p-compressed, so a measurement corruption added to it "
            "would not be additive in the measurement"
        )
    source = noise_sigma_source(config)
    if str(Axis.NOISE) in stages and supplies_noise_sigma(source):
        return (
            f"physics.data_consistency.noise_sigma_source is {source!r}, a calibrated noise "
            "level the twin's added noise would not reach"
        )
    return None


def _coil_output(config: Any) -> tuple[str | None, str | None]:
    """``(declared domain, channels)`` of ``physics.coil_processing.output``.

    The domain counts only when the arm declared it (its default is ``kspace``).
    """
    plan = coil_plan_of(getattr(config, "data", None), getattr(config, "physics", None))
    if plan is None or not plan.block_declared:
        return None, None
    _, _, domain, channels = plan.axes
    return (domain if plan.output_domain_declared else None), channels


def refuse_layout(config: Any, domain: TwinDomain, raw_input: torch.Tensor) -> str:
    """The loaded input's layout, after refusing one the twin cannot corrupt in ``domain``."""
    declared_domain, channels = _coil_output(config)
    if declared_domain in {str(d) for d in TwinDomain} and declared_domain != str(domain):
        raise ConfigurationError(
            f"validation twin: physics.coil_processing.output.domain declares "
            f"{declared_domain}, but the loader serves {domain} (loader_serves_kspace); "
            "the twin would corrupt the wrong domain"
        )
    layout = resolve_input_layout(raw_input, channels)
    if domain is TwinDomain.KSPACE and (MAGNITUDE_LAYOUT in (layout, channels)):
        raise ConfigurationError(
            "validation twin: the loader serves magnitude k-space, which has no acquired "
            "phase to add a measurement corruption to; load complex or real/imaginary "
            "interleaved k-space"
        )
    return layout

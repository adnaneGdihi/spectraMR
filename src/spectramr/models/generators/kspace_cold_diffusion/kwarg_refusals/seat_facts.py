"""Network-seat facts and refusals of the k-space generator."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.child_node import (
    DEFAULT_BACKBONE_TYPE,
    child_type,
)
from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE
from spectramr.infrastructure.physics.coil_basis import (
    NOISE_SIGMA_SOURCES,
    supplies_noise_sigma,
)
from spectramr.models.blocks.kspace_geometry_encoding import (
    resolve_geometry_planes,
)
from spectramr.models.generators.backbone_capabilities import (
    backbone_capabilities,
    score_prior_backbones,
)
from spectramr.models.generators.bridge_seats import (
    COMPRESSING_UNIT_BACKBONES,
    BackboneSeatFacts,
    SeatRefusedError,
    bridge_seat_plan,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _GEOMETRY_EXEMPT_BACKBONES,
    _IMAGE_DOMAIN_DC_BACKBONES,
    _OWN_INPUT_RESIDUAL_KNOB,
    VALID_NETWORK_LOG_SCALES,
    VALID_OUTPUT_RESIDUALS,
)

logger = logging.getLogger(__name__)


def _output_residual_defects(
    backbone_type: str, force_pure_kspace: bool, kw: Mapping[str, Any]
) -> list[str]:
    """Why ``output_residual`` cannot apply to this backbone, as messages."""
    mode = kw.get("output_residual", "none")
    if mode not in VALID_OUTPUT_RESIDUALS:
        return [f"output_residual={mode!r} is unknown. Valid: {list(VALID_OUTPUT_RESIDUALS)}."]
    if mode == "none":
        return []
    if backbone_type in _IMAGE_DOMAIN_DC_BACKBONES:
        return [
            f"output_residual={mode!r} on backbone_type={backbone_type!r}: the backbone pins the "
            "measured bins itself, so adding the input afterwards would double them."
        ]
    if backbone_type == "classical_sense":
        return [f"output_residual={mode!r} on backbone_type='classical_sense': it is a solver."]
    if backbone_type == "unet" and force_pure_kspace:
        return [
            f"output_residual={mode!r} on backbone_type='unet' with force_pure_kspace: "
            "PureKSpaceUNet is built without the bridge and never reads it. Use complex_unet."
        ]
    own = _OWN_INPUT_RESIDUAL_KNOB.get(backbone_type)
    if own is not None and bool(kw.get(own[0], own[1])):
        return [
            f"output_residual={mode!r} on backbone_type={backbone_type!r} while its own "
            f"{own[0]} is on: the input would be added twice. Set {own[0]}: false."
        ]
    return []


#: The backbones the seat plan names one by one: (unet, solver, log_compress_host).
_NAMED_SEATS: dict[str, tuple[bool, bool, bool]] = {
    "unet": (True, False, False),
    "classical_sense": (False, True, False),
    "complex_unet": (False, False, True),
}


def bridge_seat_facts(backbone_type: str) -> BackboneSeatFacts:
    """What :func:`bridge_seat_plan` reads about ``backbone_type``, from the sets that own it."""
    caps = backbone_capabilities(backbone_type)
    unet, solver, log_compress_host = _NAMED_SEATS.get(backbone_type, (False, False, False))
    return BackboneSeatFacts(
        name=backbone_type,
        unet=unet,
        solver=solver,
        reads_raw=backbone_type in _IMAGE_DOMAIN_DC_BACKBONES
        or (caps is not None and caps.reads_measurement),
        score_prior=backbone_type in score_prior_backbones(),
        kspace_features=backbone_type in COMPRESSING_UNIT_BACKBONES,
        log_compress_host=log_compress_host,
    )


def network_seat_inputs(kw: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of :func:`bridge_seat_plan` for resolved generator kwargs ``kw``."""
    source = str(kw.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE))
    return {
        "units": kw.get("network_kspace_units", "none"),
        "pure": bool(kw.get("force_pure_kspace", False)),
        "log_compress": bool(kw.get("network_log_compress", False)),
        "loader_log": bool(kw.get("kspace_log_scaled")),
        # An unknown source supplies none; the constructor refuses it on its own rule.
        "sigma_supplied": source in NOISE_SIGMA_SOURCES and supplies_noise_sigma(source),
        "backbone": bridge_seat_facts(child_type(kw, "backbone", DEFAULT_BACKBONE_TYPE)),
        "sigma_source": source,
    }


def network_seat_plan(kw: Mapping[str, Any]) -> tuple[str, ...]:
    """The seats the bridge opens for ``kw``, outermost first; raises :class:`SeatRefusedError`."""
    return bridge_seat_plan(**network_seat_inputs(kw))


def _network_seat_defects(kw: Mapping[str, Any]) -> list[str]:
    boundary = kw.get("network_log_compress", False)
    if not isinstance(boundary, bool):
        # The plan reads a boolean; any other value is one defect, not a cascade of seat rules.
        return [
            f"network_log_compress must be a boolean, got {boundary!r} ({type(boundary).__name__})."
        ]
    try:
        network_seat_plan(kw)
    except SeatRefusedError as exc:
        return list(exc.defects)
    return []


def _network_log_scale_defects(kw: Mapping[str, Any]) -> list[str]:
    """Why ``network_log_scale`` cannot apply to ``kw``, as messages."""
    scale = kw.get("network_log_scale", "unmatched")
    if scale not in VALID_NETWORK_LOG_SCALES:
        return [f"network_log_scale={scale!r} is unknown. Valid: {list(VALID_NETWORK_LOG_SCALES)}."]
    if scale == "unmatched":
        return []
    defects = []
    if kw.get("network_log_compress", False) is not True:
        defects.append(
            "network_log_scale='matched' scales the network's log1p seat, which "
            "network_log_compress: true opens; without it nothing reads the knob."
        )
    if str(kw.get("kspace_feature_norm", "none")).lower() != "rms":
        defects.append(
            "network_log_scale='matched' restores the input scale that kspace_feature_norm: rms "
            "divides out; without that norm the scale would be applied twice."
        )
    return defects


def built_geometry_planes(kw: Mapping[str, Any]) -> tuple[str, ...] | None:
    """The planes the generator builds for ``kw``; None when the declaration is a defect."""
    backbone_type = child_type(kw, "backbone", DEFAULT_BACKBONE_TYPE)
    if backbone_type in _GEOMETRY_EXEMPT_BACKBONES:
        return ()
    try:
        return resolve_geometry_planes(kw.get("kspace_geometry_planes"))
    except ValueError:
        return None

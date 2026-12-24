"""Shared simulator builder for Virtual Fiducial strategies.

``build_simulator`` maps ``config.physics.digital_twin`` (SSOT) to the
:class:`DigitalTwinSimulator` of one in-plane size; a strategy holds a
:class:`TwinProvider` that calls it once per size its data has. All VF strategies
must use this builder instead of hardcoding simulator parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.acquired_extent import acquired_region
from spectramr.core.voxel_spacing import batch_native_matrix, batch_voxel_spacing
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider, in_plane_size
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.fft_ops import _to_complex, ifft2c
from spectramr.infrastructure.training.utils.domain_inference import loss_inverts_kspace_target

logger = logging.getLogger(__name__)


#: Twin size built up front for ``patch_size: auto``, where no size is declared: it answers
#: the size-free reads at strategy init; every call builds the twin of its own input size.
_AUTO_REFERENCE_SIZE = (16, 16)


def _declared_size(data_cfg: Any) -> tuple[int, int]:
    """``data.sampling.patch_size[:2]``, the size a strategy's twin is built at up front.

    Raises:
        ValueError: The config declares no patch size; a twin is never sized by default.
    """
    sampling = getattr(data_cfg, "sampling", None)
    ps = getattr(sampling, "patch_size", None)
    if ps == "auto":
        return _AUTO_REFERENCE_SIZE
    if not ps or len(ps) < 2:
        raise ValueError(
            "a digital twin is built at data.sampling.patch_size, and this config declares "
            f"none (got {ps!r}); declare data.sampling.patch_size"
        )
    return (int(ps[0]), int(ps[1]))


def build_simulator(
    dt: Any,
    config: Any,
    device: torch.device,
    *,
    im_size: tuple[int, int],
) -> DigitalTwinSimulator:
    """Build the :class:`DigitalTwinSimulator` of ``im_size`` from the twin config ``dt``.

    The one construction route for a twin a strategy, a model or the validation seam
    holds; :class:`TwinProvider` calls it once per in-plane size. ``config`` supplies the
    field strength and the phase-encode axis.

    Raises:
        ValueError: If ``dt.enabled`` is ``False``; a caller asks for a twin only when
            the config declares one, so a disabled twin is a misconfiguration.
    """
    if not dt.enabled:
        raise ValueError(
            "physics.digital_twin.enabled is False but a Digital Twin "
            "simulator was requested. The twin is the method for VF-family "
            "strategies (virtual_fiducial, vf_admm, pma_varnet, "
            "distillation), so building one the config never asked for would "
            "make the flag decorative. Declare `physics.digital_twin.enabled: "
            "true` in the arm's YAML, or route through a strategy that does "
            "not require a twin."
        )
    # SSOT config→simulator mapping lives on the simulator (also used by the
    # transversal DigitalTwinDegradation data transform).
    simulator = DigitalTwinSimulator.from_config(
        dt,
        im_size,
        field_strength_t=config.physics.field_strength,
        phase_encode_axis=getattr(config.data.acquisition, "phase_encode_axis", None),
        arm_name=config.logging.identity.experiment,
    ).to(device)

    logger.info(
        "[build_simulator] marker=%s, motion=%s, im_size=%s on %s",
        dt.marker_type,
        dt.motion_type,
        im_size,
        device,
    )
    return simulator


@dataclass(frozen=True)
class ConfigTwinBuild:
    """The twin factory of one config: ``build_simulator`` at a requested size (picklable)."""

    dt: Any
    config: Any
    device: torch.device

    def __call__(self, size: tuple[int, int]) -> DigitalTwinSimulator:
        return build_simulator(self.dt, self.config, self.device, im_size=size)


def build_simulator_from_config(
    config: Any,
    device: torch.device,
) -> TwinProvider:
    """The strategy's twin provider for ``config.physics.digital_twin``.

    The twin of ``data.sampling.patch_size`` is built here, as before; an input of another
    in-plane size gets its own twin from the same factory.
    """
    dt = config.physics.digital_twin
    return TwinProvider(ConfigTwinBuild(dt, config, device), size=_declared_size(config.data))


def acquired_kwargs(batch: Any, twin_input: torch.Tensor) -> dict[str, Any]:
    """Twin kwargs saying where the loader's acquisition sits in ``twin_input``.

    ``{"acquired": <one region per sample>}`` for a loader batch, which the twin uses to
    refuse a crop or a window and to run a zero-padded slice at its native size; ``{}``
    without one (a direct call with tensors only), so the twin is called as before.
    """
    regions = acquired_region(batch, in_plane_size(twin_input))
    if regions is None:
        return {}
    frame = {
        "voxel_spacing_mm": batch_voxel_spacing(batch),
        "native_matrix": batch_native_matrix(batch),
    }
    return {"acquired": regions, **{k: v for k, v in frame.items() if v is not None}}


def post_twin_crop_kwargs(strategy: Any) -> dict[str, Any]:
    """``{"crop": (H, W)}`` on a training step whose patch plan crops after the twin; else ``{}``.

    Validation runs the generator in eval mode and scores whole slices, so it gets ``{}``.
    """
    plan = getattr(getattr(strategy, "env", None), "patch_plan", None)
    crop = getattr(plan, "post_twin_crop", None)
    if crop is None or not getattr(getattr(strategy, "generator_model", None), "training", False):
        return {}
    return {"crop": (int(crop[0]), int(crop[1]))}


def crop_like_twin(simulator: Any, value: torch.Tensor) -> torch.Tensor:
    """``value`` cut to the twin's last post-twin window; a bare twin never crops."""
    crop_like = getattr(simulator, "crop_like", None)
    return value if crop_like is None else crop_like(value)


def twin_image_target(config: Any, target: torch.Tensor) -> torch.Tensor:
    """The complex image a twin degrades: a volume's middle slice, k-space inverted."""
    if target.ndim == 5:
        target = target[..., target.shape[-1] // 2]
    image = _to_complex(target)
    return ifft2c(image) if loss_inverts_kspace_target(config) else image


def require_epi_profile(simulator: Any) -> None:
    """Raise if the twin's scanner profile is not EPI.

    The VF field score grades the twin's phase-encode B0 shift, which only EPI produces: a
    spin-warp profile makes that shift identically zero, so the score would be silently dead.
    """
    profile = getattr(simulator, "scanner_profile", None)
    if profile is not None and str(profile.sequence) != "epi":
        raise ValueError(
            "The virtual-fiducial field score needs the phase-encode B0 shift that only EPI "
            f"produces, but physics.digital_twin.acquisition declares sequence "
            f"{str(profile.sequence)!r} (profile {profile.name!r}). Declare sequence: epi, "
            "or drop the acquisition block."
        )


def undersampling_mask_kwargs(simulator: Any) -> dict[str, torch.Tensor]:
    """Generator kwargs carrying the simulator's last k-space sampling mask.

    Returns ``{"mask": <tensor>}`` when the most recent simulator forward pass
    applied undersampling (so the model's data-consistency layers can enforce
    consistency against the measured lines), or ``{}`` otherwise — in which
    case the generator is called exactly as before (no mask kwarg), so non-
    undersampling arms and mask-agnostic models are unaffected.

    The mask is drawn randomly per call inside the simulator and cannot be
    reconstructed afterwards, so it must be read straight off the simulator
    (``DigitalTwinSimulator.last_undersampling_mask``) right after its forward.
    """
    mask = getattr(simulator, "last_undersampling_mask", None)
    return {"mask": mask} if mask is not None else {}


__all__ = [
    "ConfigTwinBuild",
    "build_simulator",
    "acquired_kwargs",
    "build_simulator_from_config",
    "crop_like_twin",
    "post_twin_crop_kwargs",
    "require_epi_profile",
    "undersampling_mask_kwargs",
]

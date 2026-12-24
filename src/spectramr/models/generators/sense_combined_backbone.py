r"""A coil-agnostic image-domain backbone: SENSE-combine, a 2-channel network, SENSE-expand.

The bridge hands the backbone linear coil images ``x_c`` (``[B, 2C, H, W]``, Re/Im
interleaved) and FFTs what it returns. This seat computes

.. math::

    z = \sum_c \overline{S_c}\, x_c, \qquad \hat x_c = S_c\, U_\theta(z, t),

with unit coil-RSS maps whose per-pixel phase is anchored
(:func:`~spectramr.infrastructure.physics.coil_basis.anchor_map_phase`) on the MEASURED
k-space restricted to the process's guaranteed ACS core (a fixed centred band of lines read
from the accelerator), which the generator builds once per
measurement (``anchor_kspace``): the same tensor at every rung, in training, validation,
sampling and predict. Two repetitions y1 and y2 of one slice each anchor on their own
measured ACS, as the deployed model does. Every weight sits in the one-complex-channel
``U_\theta``, so the parameter tree does not depend on ``C``, a coil permutation permutes
the output, and a zeroed coil with a zeroed map is a removed coil. The bridge's entry
``ifft2c`` and exit ``fft2c`` complete the SENSE operator.

The output is rank one per pixel: it lies in the span of ``S``. On unmeasured bins the
loss therefore has an irreducible floor ``||(I - P_S) x_target||^2`` -- about
``(C - 1) / C`` of white per-coil noise, plus the map-model error, plus the whole target
wherever the maps are zero. An arm built on this seat states that floor.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.model import is_coil_agnostic_backbone
from spectramr.infrastructure.physics.coil_basis import anchor_map_phase
from spectramr.infrastructure.physics.dc_settings import resolve_effective_dc
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.generators.backbone_builders import BackboneBuildContext, register_backbone
from spectramr.models.generators.backbone_capabilities import BackboneCapabilities
from spectramr.models.generators.backbone_params import SenseCombinedParams
from spectramr.models.generators.e2e_varnet_backbone import (
    complex_coil_maps,
    physics_precision,
)
from spectramr.models.generators.kwarg_namespace import keys_with_prefix

__all__ = [
    "NAME",
    "SenseCombinedBackbone",
    "acquisition_defects",
    "sense_combined_seat_defects",
]

NAME = "sense_combined_unet"

#: Knobs whose mechanism is sized or keyed by a fixed coil count or acts outside this seat.
_FIXED_WIDTH_KNOBS = ("num_physical_coils", "legacy_rep_fusion", "reference_channels")


def acquisition_defects(kw: Mapping[str, Any]) -> list[str]:
    """An acquisition whose masks can miss the guaranteed ACS core the anchor reads."""
    from spectramr.infrastructure.physics.sampling import (
        family_nests_by_construction,
        family_reads_line_axis,
        guaranteed_core_kind,
    )
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    accel = kw.get("acceleration_config")
    try:
        resolved = resolve_undersampling_kwargs(
            accel, kw, phase_encode_axis=kw.get("phase_encode_axis")
        )
        family = str(resolved["mask_type"])
        is_line = family_reads_line_axis(family)
        by_construction = family_nests_by_construction(family)
        has_core = guaranteed_core_kind(family) == "lines"
    except (KeyError, ValueError) as exc:
        return [f"backbone_type: {NAME} cannot resolve the acquisition mask: {exc}"]
    defects: list[str] = []
    if not is_line:
        defects.append(
            f"backbone_type: {NAME} anchors the coil-map phase on a centred ACS core, which "
            f"only a 1-D Cartesian line mask has; acceleration_type={family!r} is not one."
        )
    elif resolved.get("mask_direction") is None:
        defects.append(
            f"acceleration_type={family!r} without undersampling.mask_direction on backbone_type: "
            f"{NAME}: the family then builds a 2-D point mask with no line core. Declare "
            "mask_direction (phase)."
        )
    if is_line and not has_core:
        defects.append(
            f"acceleration_type={family!r} on backbone_type: {NAME} declares no guaranteed ACS core "
            "(guaranteed_core_lines), so the anchor box cannot be read from the mask code. Use "
            "density_nested."
        )
    # Every mask must keep the core measured; a crash at the first rung that drops it
    # would spend a GPU allocation, so a cascade that can drop it is refused.
    if is_line and not by_construction and not resolved["enforce_nested"]:
        defects.append(
            f"acceleration_type={family!r} with undersampling.enforce_nested: false on backbone_type: "
            f"{NAME}: the family does not nest by construction, so a rung can drop the ACS core "
            "the anchor reads. Set enforce_nested: true or use density_nested."
        )
    if is_line and not by_construction and resolved["enable_dynamic_mask"]:
        defects.append(
            f"undersampling.enable_dynamic_mask with acceleration_type={family!r} on backbone_type: "
            f"{NAME}: enforce_nested covers only the fixed-seed cascade, so a dynamic training "
            "draw can drop the ACS core. Disable it or use density_nested."
        )
    fractions = {k: resolved.get(k) for k in ("center_fraction", "min_center_fraction")}
    empty = sorted(k for k, v in fractions.items() if v is not None and float(v) <= 0)
    if empty:
        defects.append(f"backbone_type: {NAME} needs an always-acquired centre; {empty} are 0.")
    allowed = accel.get("allow_non_acquirable_mask") if isinstance(accel, Mapping) else None
    if allowed is None:
        allowed = getattr(accel, "allow_non_acquirable_mask", False)
    if allowed:
        defects.append(
            f"undersampling.allow_non_acquirable_mask on backbone_type: {NAME}: a non-line mask "
            "has no ACS core to anchor the coil maps on."
        )
    return defects


def sense_combined_seat_defects(kw: Mapping[str, Any]) -> list[str]:
    """The arm-level declarations the coil-agnostic seat needs, as messages."""
    defects: list[str] = []
    if bool(kw.get("force_pure_kspace", False)):
        defects.append(
            f"backbone_type: {NAME} runs on the bridge's coil images; set force_pure_kspace: false."
        )
    if kw.get("condition_with_smaps") is not False:
        defects.append(
            f"backbone_type: {NAME} reads the coil maps as the smaps tensor; concatenated map "
            "channels would pin the coil count. Declare condition_with_smaps: false."
        )
    planes = kw.get("kspace_geometry_planes")
    if not isinstance(planes, (list, tuple)) or planes:
        defects.append(
            f"backbone_type: {NAME} reads the coil field only; declare kspace_geometry_planes: [] "
            "(absent means every plane)."
        )
    if kw.get("output_residual", "none") != "none":
        defects.append(
            f"output_residual={kw['output_residual']!r} on backbone_type: {NAME}: the output is "
            "S z, already in the measured coils' subspace. Remove the key."
        )
    fixed = [k for k in _FIXED_WIDTH_KNOBS if kw.get(k) not in (None, 0, False)]
    if fixed:
        defects.append(
            f"{fixed} assume a fixed coil count, which backbone_type: {NAME} does not have. Remove them."
        )
    bands = keys_with_prefix(kw, "radial_band", unset=(None, 0))
    if bands:
        defects.append(
            f"{bands} are radial-band knobs that backbone_type: {NAME} refuses. Remove them."
        )
    if not resolve_effective_dc(model_kwargs=kw).enabled:
        defects.append(
            f"backbone_type: {NAME} returns an unconstrained S z; use_dc: false or a 'no DC' "
            "dc_method removes the generator DC that pins the measured lines. Enable DC."
        )
    defects.extend(acquisition_defects(kw))
    return defects


class SenseCombinedBackbone(nn.Module):
    """``[B, 2C, H, W]`` coil images in and out, any ``C``, through a 2-channel inner network."""

    reads_coil_maps = True

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @property
    def mechanism_record(self) -> dict[str, Any]:
        """What the seat does with the process inputs, for provenance."""
        return {
            "backbone": NAME,
            "coil_agnostic": is_coil_agnostic_backbone(NAME),
            "inner": type(self.inner).__name__,
            "combine": "z = sum_c conj(S_c) x_c on unit coil-RSS maps (image domain)",
            "expand": "S_c U(z): the bridge's exit fft2c completes sense_forward",
            "map_phase": "anchored: S * exp(i angle(sum_c conj(S_c) ifft2c(y * core)_c))",
            "acs": (
                "measured y on the process's guaranteed core (accelerator.guaranteed_core_lines): "
                "the same box at every rung, draw, and in sample() and predict"
            ),
            "output_rank": "one per pixel, in span(S)",
            "loss_floor": "||(I - P_S) x_target||^2 on unmeasured bins",
            "timestep": "read by the inner network",
            "dc": "none inside; the generator's DC layer follows",
        }

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Checkpoint the inner network; the physics around it holds no activations worth it."""
        self.inner.set_grad_checkpointing(enable)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *,
        smaps: torch.Tensor | None = None,
        anchor_kspace: torch.Tensor | None = None,
        contrast_emb: torch.Tensor | None = None,
        max_timesteps: float | None = None,
        timestep_scale: str | None = None,
    ) -> torch.Tensor:
        """``x``: linear coil images ``[B, 2C, H, W]``; returns the same layout and shape.

        ``anchor_kspace`` is the linear measured k-space on the guaranteed ACS core, in
        ``x``'s coil layout (complex or interleaved); the generator builds it.
        """
        if smaps is None or anchor_kspace is None:
            raise ValueError(
                f"backbone_type={NAME} needs the coil maps and the measured ACS reference; got "
                f"smaps={'set' if smaps is not None else None}, "
                f"anchor_kspace={'set' if anchor_kspace is not None else None}."
            )
        if x.shape[1] % 2:
            raise ValueError(
                f"backbone_type={NAME} needs Re/Im-interleaved coils, got {x.shape[1]} channels."
            )
        with physics_precision(x.device):
            image = interleaved_to_complex(x.float())
            maps = complex_coil_maps(smaps.to(x.device), image.shape[1], backbone=NAME)
            acs = (
                anchor_kspace
                if anchor_kspace.is_complex()
                else interleaved_to_complex(anchor_kspace.float())
            )
            maps = anchor_map_phase(maps, acs.to(device=x.device, dtype=torch.complex64))
            combined = torch.einsum("bchw,bchw->bhw", maps.conj(), image).unsqueeze(1)
        conditioning: dict[str, Any] = {
            "contrast_emb": contrast_emb,
            "max_timesteps": max_timesteps,
        }
        if timestep_scale is not None:
            conditioning["timestep_scale"] = timestep_scale
        z = self.inner(complex_to_interleaved(combined), timesteps, **conditioning)
        with physics_precision(x.device):
            return complex_to_interleaved(maps * interleaved_to_complex(z.float())).float()


@register_backbone(
    NAME,
    capabilities=BackboneCapabilities(
        reads_timestep=True,
        reads_mask=False,
        reads_coil_maps=True,
        reads_measurement=True,
        coil_agnostic=is_coil_agnostic_backbone(NAME),
        knob_defects=sense_combined_seat_defects,
    ),
    params=SenseCombinedParams,
)
def _build_sense_combined_unet(ctx: BackboneBuildContext, params: SenseCombinedParams) -> nn.Module:
    if ctx.feature_domain != "image":
        raise ValueError(
            f"backbone_type: {NAME} needs the image-domain bridge; set force_pure_kspace: false."
        )
    if ctx.in_channels != ctx.out_channels or ctx.out_channels % 2 or ctx.geometry_channels:
        raise ValueError(
            f"backbone_type: {NAME} reads exactly the coil field it predicts (got in_channels="
            f"{ctx.in_channels}, out_channels={ctx.out_channels}, geometry_channels="
            f"{ctx.geometry_channels}); declare condition_with_smaps: false and kspace_geometry_planes: []."
        )
    if ctx.reference_channels:
        raise ValueError(
            f"backbone_type: {NAME} takes no prepended reference; remove reference_channels."
        )
    if ctx.time_embedding_dim is None:
        raise ValueError(
            f"backbone_type: {NAME} sizes its time MLP from the build context's time_embedding_dim."
        )
    # Lazy: complex_unet imports the generator module, which imports this registry.
    from spectramr.models.generators.complex_unet import ComplexUNet

    inner = ComplexUNet(
        in_channels=2,
        out_channels=2,
        features=ctx.features,
        time_embedding_dim=ctx.time_embedding_dim,
        img_size=ctx.img_size,
        padding_mode="circular",
        feature_domain="image",
    )
    return SenseCombinedBackbone(inner)

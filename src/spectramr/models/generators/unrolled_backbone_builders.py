"""Registry builders for the unrolled SENSE baselines (``e2e_varnet``, ``modl``).

Both sit in the image-domain seat: the bridge's coil images in and out, the rung mask as
their only rung signal, and the coil field as their whole state. :func:`unrolled_seat_defects`
states that seat for the config check; the builders enforce the part a build context can see.
Kept out of ``backbone_builders.py``, which is over the file-size ceiling.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from spectramr.config.schemas.backbone_family_moves import FAMILY_MOVES, legacy_knobs
from spectramr.infrastructure.physics.dc_settings import resolve_effective_dc
from spectramr.models.blocks.unrolled_denoisers import ModlResidualCNN
from spectramr.models.generators.backbone_builders import BackboneBuildContext, register_backbone
from spectramr.models.generators.backbone_capabilities import BackboneCapabilities
from spectramr.models.generators.backbone_params import (
    ClassicalSenseParams,
    E2EVarNetParams,
    ModlParams,
)
from spectramr.models.generators.classical_sense_backbone import (
    CLASSICAL_KNOBS,
    ClassicalSenseBackbone,
)
from spectramr.models.generators.e2e_varnet_backbone import (
    E2E_VARNET_KNOBS,
    E2EVarNetBackbone,
    e2e_varnet_knob_defects,
)
from spectramr.models.generators.modl_backbone import MODL_KNOBS, ModlBackbone, modl_knob_defects

__all__ = ["unrolled_seat_defects"]


def unrolled_seat_defects(backbone_type: str, kw: Mapping[str, Any]) -> list[str]:
    """The arm-level declarations an image-domain coil-field backbone needs."""
    defects: list[str] = []
    if bool(kw.get("force_pure_kspace", False)):
        defects.append(
            f"backbone_type: {backbone_type} runs on the bridge's coil images; set "
            "force_pure_kspace: false."
        )
    if kw.get("condition_with_smaps") is not False:
        defects.append(
            f"backbone_type: {backbone_type} takes the coil maps as the smaps tensor, not as "
            "concatenated channels; declare condition_with_smaps: false."
        )
    planes = kw.get("kspace_geometry_planes")
    if not isinstance(planes, (list, tuple)) or planes:
        defects.append(
            f"backbone_type: {backbone_type} reads the coil field only; declare "
            "kspace_geometry_planes: [] (absent means every plane)."
        )
    if kw.get("output_residual", "none") != "none":
        defects.append(
            f"output_residual={kw['output_residual']!r} on backbone_type: {backbone_type}: it "
            "returns the coil field itself. Remove the key."
        )
    # use_dc / dc_method arrive from physics.data_consistency through resolve_generator_kwargs.
    dc = resolve_effective_dc(model_kwargs=kw)
    if not dc.enabled:
        defects.append(
            f"backbone_type: {backbone_type} is followed by the generator's hard DC; "
            "use_dc: false (physics.data_consistency.enabled) or a 'no DC' dc_method "
            "removes it. Enable DC."
        )
    elif dc.method != "hard":
        defects.append(
            f"backbone_type: {backbone_type} is followed by the generator's hard DC, got "
            f"dc_method={dc.method!r}; declare dc_method: hard "
            "(physics.data_consistency.method)."
        )
    return defects


def _arm_defects(
    backbone_type: str, knob_defects: Callable[[Mapping[str, Any]], list[str]]
) -> Callable[[Mapping[str, Any]], list[str]]:
    # The knob rules are keyed by the flat names; a declared node's params are read through them.
    return lambda kw: [
        *unrolled_seat_defects(backbone_type, kw),
        *knob_defects({**kw, **legacy_knobs(kw)}),
    ]


def _check_build(backbone_type: str, ctx: BackboneBuildContext, knob_defects: list[str]) -> None:
    if ctx.feature_domain != "image":
        raise ValueError(
            f"backbone_type: {backbone_type} needs the image-domain bridge; set force_pure_kspace: false."
        )
    if ctx.in_channels != ctx.out_channels or ctx.out_channels % 2 or ctx.geometry_channels:
        raise ValueError(
            f"backbone_type: {backbone_type} reads exactly the coil field it predicts (got "
            f"in_channels={ctx.in_channels}, out_channels={ctx.out_channels}, geometry_channels="
            f"{ctx.geometry_channels}); declare condition_with_smaps: false and "
            "kspace_geometry_planes: []."
        )
    if knob_defects:
        raise ValueError(f"backbone_type: {backbone_type}: " + " ".join(knob_defects))


def _unrolled(
    name: str,
    knob_defects: Callable[[Mapping[str, Any]], list[str]],
    *,
    reads_coil_maps: bool | None,
) -> BackboneCapabilities:
    # Under the nested ladder the rung mask fixes the rung, so the timestep is not needed.
    return BackboneCapabilities(
        reads_timestep=False,
        reads_mask=True,
        reads_contrast=False,
        reads_coil_maps=reads_coil_maps,
        knob_defects=_arm_defects(name, knob_defects),
    )


def _knobs(name: str, params: Any) -> dict[str, Any]:
    """The declared params under the flat names the knob rules and defaults are keyed by."""
    moves = next(m for names, m in FAMILY_MOVES.items() if name in names)
    prefix = "backbone.params."
    return {
        key: getattr(params, path.removeprefix(prefix))
        for key, path in moves.items()
        if path.startswith(prefix) and getattr(params, path.removeprefix(prefix)) is not None
    }


# e2e_varnet's sens_maps param decides per instance whether it reads the maps.
@register_backbone(
    "e2e_varnet",
    capabilities=_unrolled("e2e_varnet", e2e_varnet_knob_defects, reads_coil_maps=None),
    params=E2EVarNetParams,
)
def _build_e2e_varnet(ctx: BackboneBuildContext, params: E2EVarNetParams) -> nn.Module:
    declared = _knobs("e2e_varnet", params)
    _check_build("e2e_varnet", ctx, e2e_varnet_knob_defects(declared))
    knobs = E2E_VARNET_KNOBS

    def pick(key: str) -> Any:
        return declared.get(key, knobs[key].default)

    sens_maps = pick("e2e_varnet_sens_maps")
    estimated = sens_maps == "estimated"
    return E2EVarNetBackbone(
        ctx.out_channels,
        num_cascades=pick("e2e_varnet_num_cascades"),
        chans=pick("e2e_varnet_chans"),
        pools=pick("e2e_varnet_pools"),
        sens_maps=sens_maps,
        sens_chans=pick("e2e_varnet_sens_chans") if estimated else None,
        sens_pools=pick("e2e_varnet_sens_pools") if estimated else None,
    )


@register_backbone(
    "modl",
    capabilities=_unrolled("modl", modl_knob_defects, reads_coil_maps=True),
    params=ModlParams,
)
def _build_modl(ctx: BackboneBuildContext, params: ModlParams) -> nn.Module:
    declared = _knobs("modl", params)
    _check_build("modl", ctx, modl_knob_defects(declared))

    def pick(key: str) -> Any:
        return declared.get(key, MODL_KNOBS[key].default)

    num_unrolls = pick("modl_num_unrolls")
    # The shared denoiser's BN updates once per unroll, so one forward moves it like one step.
    denoiser = ModlResidualCNN(
        features=pick("modl_features"),
        layers=pick("modl_layers"),
        momentum=0.1 / num_unrolls,
    )
    return ModlBackbone(
        ctx.out_channels,
        denoiser=denoiser,
        num_unrolls=num_unrolls,
        cg_iterations=pick("modl_cg_iterations"),
        lambda_init=pick("modl_lambda_init"),
    )


@register_backbone(
    "classical_sense",
    capabilities=BackboneCapabilities(reads_contrast=False, reads_coil_maps=True),
    params=ClassicalSenseParams,
)
def _build_classical_sense(ctx: BackboneBuildContext, params: ClassicalSenseParams) -> nn.Module:
    return ClassicalSenseBackbone(
        ctx.out_channels,
        kspace_log_scaled=ctx.kspace_log_scaled,
        knobs=dict.fromkeys(CLASSICAL_KNOBS) | _knobs("classical_sense", params),
    )

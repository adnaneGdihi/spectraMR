"""The per-backbone kwarg refusals of the k-space generator."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.backbone_family_moves import legacy_knobs
from spectramr.config.schemas.child_node import (
    DEFAULT_BACKBONE_TYPE,
    child_params,
    child_type,
)
from spectramr.models.blocks.kspace_geometry_encoding import (
    resolve_geometry_planes,
)
from spectramr.models.generators.backbone_capabilities import (
    backbone_knob_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _GEOMETRY_EXEMPT_BACKBONES,
    _IMAGE_DOMAIN_DC_BACKBONES,
    _INERT_CONV_REASON,
    _RADIAL_BAND_TOKEN_KNOBS,
    _USE_COMPLEX_CONV_READERS,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.attention_defects import (
    generator_attention_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
    KwargRefusal,
    _branch_owned_knob_refusals,
    _named_keys,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.conditioning import (
    _conditioning_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
    _network_log_scale_defects,
    _network_seat_defects,
    _output_residual_defects,
    built_geometry_planes,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
    LEGACY_MARKERS_KNOB,
    legacy_markers_defects,
)
from spectramr.models.generators.kspace_geometry_stamp import (
    PE_GAP_RULE_KNOB,
    pe_gap_rule_defects,
)
from spectramr.models.generators.kspace_horizon_stamp import (
    CROSS_HORIZON_KNOB,
    LEGACY_TIMESTEPS_KNOB,
    cross_horizon_defects,
    legacy_timesteps_defects,
    model_kwargs_horizon,
)
from spectramr.models.generators.kspace_line_tokens import LINE_AXES, LINE_BACKBONES
from spectramr.models.generators.kwarg_namespace import (
    keys_with_prefix,
)
from spectramr.models.generators.token_geometry import token_geometry_defects

logger = logging.getLogger(__name__)


#: Backbones with no real-valued path: (refused only under force_pure_kspace, the reason).
_NO_REAL_CONV_PATH: dict[str, tuple[bool, str]] = {
    "unet": (
        True,
        "use_complex_conv=False with force_pure_kspace on backbone_type='unet': "
        "PureKSpaceUNet is complex by construction and has no real-valued path. "
        "Drop the key or set true.",
    ),
    "swin_diff_rec": (
        False,
        "use_complex_conv=False on backbone_type='swin_diff_rec': SwinDiffRec has no "
        "real-valued block path and raises at build. Drop the key or set true.",
    ),
}


def backbone_kwargs_refusals(model_kwargs: Mapping[str, Any] | None) -> list[KwargRefusal]:
    """Every ``backbone_type`` x ``model_kwargs`` incompatibility in an arm, keyed.

    **The one owner of these rules** (CLAUDE.md #17). The constructor raises on the
    first entry; the ``model_kwargs_reach_the_constructor`` witness reports all of
    them as REFUSED from the frozen config, without building the model. Before #2047 the
    rules lived only in the constructor, so ``audit --strict`` passed four arms that
    then died at generator construction. Absent keys take the constructor's defaults.
    ``use_complex_conv`` is legal only on the backbones that read it; any other
    declaration is inert and raises (#1461).
    """
    kw = dict(model_kwargs or {})
    backbone_type = child_type(kw, "backbone", DEFAULT_BACKBONE_TYPE)
    force_pure_kspace = bool(kw.get("force_pure_kspace", False))
    feature_norm = kw.get("kspace_feature_norm", "none")
    bands = kw.get("radial_band_tokens_bands", 0)
    defects: list[KwargRefusal] = []

    def refuse(keys: tuple[str, ...] | list[str], message: str) -> None:
        defects.append(KwargRefusal(tuple(keys), message))

    def refuse_named(messages: list[str], selector: bool = False) -> None:
        defects.extend(KwargRefusal(_named_keys(m, kw, selector), m) for m in messages)

    if "input_residual" in kw:
        # On kspace_former the resolver folds it away first, so reaching here means a bypass.
        refuse(
            ("input_residual",),
            f"model_kwargs.input_residual is not read by backbone_type={backbone_type!r}: the "
            "generator's output_residual owns the input residual. Declare "
            "model_kwargs.output_residual: input (or none) instead.",
        )
    if "radial_band_tokens_rungs" in kw:
        refuse(
            ("radial_band_tokens_rungs",),
            "radial_band_tokens_rungs is derived from the process's timestep count, "
            "not declared. Remove it; training.diffusion.timesteps already owns that fact.",
        )
    # A declared node's params, under the flat names the classical rules are keyed by.
    kw = {**kw, **legacy_knobs(kw)}
    declared_classical = keys_with_prefix(kw, "classical_", unset=(None,))
    if backbone_type == "classical_sense":
        from spectramr.models.generators.classical_sense_backbone import (
            CLASSICAL_KNOBS,
            classical_knob_defects,
        )

        unknown_classical = sorted(set(declared_classical) - set(CLASSICAL_KNOBS))
        if unknown_classical:
            refuse(
                unknown_classical,
                f"{unknown_classical} are not knobs of backbone_type: classical_sense; "
                f"it reads {list(CLASSICAL_KNOBS)}.",
            )
        refuse_named(classical_knob_defects(kw))
    elif declared_classical:
        refuse(
            declared_classical,
            f"{declared_classical} are read only by backbone_type: classical_sense "
            f"(got {backbone_type!r}). Remove them.",
        )
    refuse_named(backbone_knob_defects(backbone_type, kw))
    defects.extend(_branch_owned_knob_refusals(backbone_type, force_pure_kspace, kw))
    unknown = [
        k
        for k in keys_with_prefix(kw, "radial_band_tokens")
        if k not in _RADIAL_BAND_TOKEN_KNOBS and k != "radial_band_tokens_rungs"
    ]
    if unknown:
        refuse(
            unknown,
            f"Unrecognised radial band token knob(s) {unknown}. This constructor "
            "absorbs **kwargs, so a misspelled knob runs as the control in silence.",
        )

    if "kspace_geometry_planes" in kw:
        if backbone_type in _GEOMETRY_EXEMPT_BACKBONES:
            refuse(
                ("kspace_geometry_planes",),
                f"kspace_geometry_planes applies only to backbones built with geometry "
                f"planes, not backbone_type={backbone_type!r}.",
            )
        try:
            resolve_geometry_planes(kw["kspace_geometry_planes"])
        except ValueError as exc:
            refuse(("kspace_geometry_planes",), str(exc))
    if "kspace_geometry_gain_planes" in kw:
        refuse(
            ("kspace_geometry_gain_planes",),
            "kspace_geometry_gain_planes is derived from kspace_geometry_planes and "
            "the backbone; declare kspace_geometry_planes instead.",
        )
    if PE_GAP_RULE_KNOB in kw:
        for message in pe_gap_rule_defects(kw[PE_GAP_RULE_KNOB], built_geometry_planes(kw)):
            refuse((PE_GAP_RULE_KNOB,), message)

    line_knobs = keys_with_prefix(kw, "line_ax")
    if backbone_type in LINE_BACKBONES:
        if line_knobs not in ([], ["line_axis"]):
            refuse(
                line_knobs,
                f"Unrecognised line-token knob(s) {line_knobs}; the knob is 'line_axis'.",
            )
        elif "line_axis" in kw and kw["line_axis"] not in LINE_AXES:
            refuse(("line_axis",), f"line_axis={kw['line_axis']!r}; expected one of {LINE_AXES}.")
        inert = sorted(k for k in ("patch_size", "window_size", "cab_weight") if k in kw)
        if inert:
            refuse(
                inert,
                f"{inert} are patch/window knobs that backbone_type={backbone_type!r} never "
                "reads: it tokenises whole k-space lines (see line_axis).",
            )
    elif line_knobs:
        refuse(
            line_knobs,
            f"line_axis applies only to the line-token backbones, not {backbone_type!r}.",
        )

    domain = "kspace" if force_pure_kspace else "image"
    side = kw.get("img_size") or kw.get("image_size")
    # A migrated backbone declares its token knobs and patch size in its node's params.
    knobs = {**kw, **child_params(kw, "backbone")}
    refuse_named(
        token_geometry_defects(backbone_type, domain, knobs.get("patch_size"), side, knobs)
    )
    refuse_named(_conditioning_defects(backbone_type, kw), selector=True)

    if backbone_type != "complex_unet":
        if str(feature_norm).lower() != "none":
            refuse(
                ("kspace_feature_norm",),
                f"kspace_feature_norm={feature_norm!r} applies only to "
                f"backbone_type='complex_unet', not {backbone_type!r}.",
            )
        if bands:
            refuse(
                ("radial_band_tokens_bands",),
                f"radial_band_tokens_bands={bands} applies only to "
                f"backbone_type='complex_unet', not {backbone_type!r}: no other "
                "backbone exposes a per-up-step seam for it.",
            )
    elif bands and not force_pure_kspace:
        refuse(
            ("radial_band_tokens_bands",),
            "radial_band_tokens_bands needs force_pure_kspace: true -- the annuli are "
            "k-space annuli, and without it the decoder's feature maps are images.",
        )

    # The bridge is the single owner of domain conversion: force_pure_kspace skips
    # its entry ifft2c, so an image-domain DC backbone would FFT k-space a second time
    # and enforce DC in the wrong domain with no shape error. A pure-k-space VarNet
    # needs a k-space-native DC operator, which is a new component, not a flag.
    if force_pure_kspace and backbone_type in _IMAGE_DOMAIN_DC_BACKBONES:
        refuse(
            ("force_pure_kspace",),
            f"backbone_type={backbone_type!r} performs data consistency "
            "internally on IMAGE-domain tensors (its MaskedReplacementDataConsistency "
            "FFTs its own input), so force_pure_kspace=true would hand it "
            "k-space and cause a second forward transform -- DC applied in "
            "the wrong domain. Set model_kwargs.force_pure_kspace: false so "
            "FourierBridgeNetwork performs the entry ifft2c, or choose "
            "backbone_type: 'complex_unet', which is k-space-native.",
        )

    declared_cc = kw.get("use_complex_conv")
    if declared_cc is not None:
        pure_only, no_real_path = _NO_REAL_CONV_PATH.get(backbone_type, (False, None))
        if no_real_path and not bool(declared_cc) and (force_pure_kspace or not pure_only):
            refuse(("use_complex_conv",), no_real_path)
        elif backbone_type != "unet" and backbone_type not in _USE_COMPLEX_CONV_READERS:
            reason = _INERT_CONV_REASON.get(backbone_type, "it absorbs the flag and never reads it")
            refuse(
                ("use_complex_conv",),
                f"use_complex_conv={bool(declared_cc)} is inert on backbone_type={backbone_type!r}: "
                f"{reason}. Drop the key (#1461).",
            )

    for message in _output_residual_defects(backbone_type, force_pure_kspace, kw):
        refuse(("output_residual",), message)
    refuse_named(_network_seat_defects(kw))
    for message in _network_log_scale_defects(kw):
        refuse(("network_log_scale",), message)
    horizon = model_kwargs_horizon(kw)
    for message in legacy_timesteps_defects(kw.get(LEGACY_TIMESTEPS_KNOB), horizon):
        refuse((LEGACY_TIMESTEPS_KNOB,), message)
    for message in cross_horizon_defects(kw.get(CROSS_HORIZON_KNOB)):
        refuse((CROSS_HORIZON_KNOB,), message)
    for message in legacy_markers_defects(kw.get(LEGACY_MARKERS_KNOB), backbone_type):
        refuse((LEGACY_MARKERS_KNOB,), message)
    for message in generator_attention_kwargs_defects(backbone_type, kw):
        refuse(("kan_dual_domain_kwargs",), message)

    if "num_repetitions" in kw:
        refuse(
            ("num_repetitions",),
            "num_repetitions builds ComplexRepetitionFusion, whose repetition-major "
            "[B, Reps, Coils, Ky, Kx] gate no dataset satisfies (M4Raw stacks repetitions "
            "last), so the fusion never runs. Remove the key until the layout is decided (#1463).",
        )
    return defects

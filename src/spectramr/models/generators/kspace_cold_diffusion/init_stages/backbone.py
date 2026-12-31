"""``KSpaceColdDiffusionGenerator.__init__`` stage: complex_unet gate, smaps concat, geometry, backbone build."""

import logging

from spectramr.models.blocks.attention_plan import (
    fourier_bridge_built,
)
from spectramr.models.blocks.kspace_geometry_encoding import (
    resolve_geometry_planes,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    DEFAULT_CONDITION_WITH_SMAPS,
)
from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.network import (
    FourierBridgeNetwork,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.smaps import (
    resolve_expects_smaps_concat,
)
from spectramr.models.generators.kspace_cold_diffusion.pure_unet import PureKSpaceUNet
from spectramr.models.generators.kspace_geometry_stamp import (
    DEFAULT_PE_GAP_RULE,
    PE_GAP_RULE_KNOB,
    geometry_line_dim,
    stamp_geometry_rule,
)
from spectramr.models.reconstruction.unet import AttentionType, UNetConfig

logger = logging.getLogger(__name__)


def build_network(
    self,
    in_channels,
    out_channels,
    num_layers,
    attention_type,
    time_embedding_dim,
    use_complex_conv,
    kspace_log_scaled,
    phase_encode_axis,
    attn_enum,
    backbone_node,
    backbone_type,
    block_enum,
    features,
    force_pure_kspace,
    kwargs,
    legacy_rep_fusion,
    norm_enum,
    plan,
):
    geometry_planes = resolve_geometry_planes(kwargs.pop("kspace_geometry_planes", None))
    declared_pe_gap_rule = kwargs.pop(PE_GAP_RULE_KNOB, None)
    self._pe_gap_rule_setting = (
        DEFAULT_PE_GAP_RULE if declared_pe_gap_rule is None else str(declared_pe_gap_rule)
    )

    self._gate_complex_unet_knobs(kwargs, backbone_type)

    # F-SPADE (2026-05-24 smoke_audit_20260524): fail loud on a silent
    # SPADE fallback. ``SPADEBlock`` / ``SPADEEncoder``
    # (models/blocks/spade.py) have NO consumer in any
    # kspace_cold_diffusion backbone — the ``spade_hidden_channels`` /
    # ``spade_norm_type`` model_kwargs were silently dropped, so
    # ``experiment_11b_spade_cold_diffusion`` ran as a plain
    # ``complex_unet`` and its "SPADE" outputs were indistinguishable
    # from the non-SPADE base (a mislabeled arm that would pollute the
    # sim2rank pool). CLAUDE.md #9 forbids silent fallbacks: surface the
    # misconfiguration at build time instead of faking SPADE results.
    # To run a real SPADE arm, wire ``SPADEEncoder`` into the decoder
    # levels and plumb a marker tensor through ``forward`` (a feature
    # task — the marker semantics must be decided), then register the
    # backbone as SPADE-aware here. See
    # TODO/audit/smoke_audit_20260524.md §F-SPADE.
    _spade_only_kwargs = [k for k in ("spade_hidden_channels", "spade_norm_type") if k in kwargs]
    if _spade_only_kwargs:
        raise ValueError(
            f"SPADE kwargs {_spade_only_kwargs} were supplied in "
            f"model_kwargs but no kspace_cold_diffusion backbone consumes "
            f"them — SPADEBlock/SPADEEncoder (models/blocks/spade.py) are "
            f"not wired into backbone_type={backbone_type!r}. This "
            f"previously ran silently as a plain backbone (CLAUDE.md #9 "
            f"forbids silent fallbacks). Wire SPADE into the decoder and "
            f"plumb a marker through forward(), or remove the spade_* "
            f"kwargs to run an honest non-SPADE baseline. See "
            f"TODO/audit/smoke_audit_20260524.md §F-SPADE."
        )

    # The training strategy ALWAYS concatenates S-maps onto the noisy
    # input along the channel dim for kspace_cold_diffusion (see
    # diffusion.py::_prepare_diffusion_inputs). The S-maps share the
    # noisy input's channel count, so the backbone receives 2 ×  # noqa: RUF003
    # in_channels. Toggleable via condition_with_smaps=False for
    # configs that want to disable S-map conditioning entirely (in
    # which case the strategy must also be configured to skip the
    # concat — TODO: surface a config flag for that path).
    self.condition_with_smaps = bool(
        kwargs.pop("condition_with_smaps", DEFAULT_CONDITION_WITH_SMAPS)
    )
    # Internal-DC backbones (diff_varnet / diff_varnet_kan) must receive an
    # input width equal to the measured k-space (== in_channels) because
    # their per-cascade MaskedReplacementDataConsistency compares the channel-preserved
    # prediction against the un-doubled measured k-space. Skip the S-map
    # channel-doubling for them.
    # See KSpaceColdDiffusionGenerator._INTERNAL_DC_BACKBONES.
    #
    # NOTE: they are NOT "still conditioned through the learned
    # ChannelAdapter projection" — that adapter is built inside
    # ``FourierBridgeNetwork.forward`` and is therefore never trained (see
    # the width-contract raise there). They simply receive no S-maps.
    #
    # [ONE OWNER — CLAUDE.md #17] ``expects_smaps_concat`` is the single
    # predicate that decides BOTH the backbone's input width here AND
    # whether any caller may concatenate S-maps onto the stack. It used to
    # be a local, so every downstream site invented its own spelling and
    # they disagreed: ``forward``'s dead ``in_channels == out_channels * 2``
    # gate, a ``_no_concat_backbones`` set that contradicted
    # ``_INTERNAL_DC_BACKBONES`` on ``complex_unet``, and a training
    # strategy that concatenated unconditionally. Read this attribute;
    # never re-derive the rule.
    # Hoisted to module scope (#1387) so the config auditor can reach the
    # SAME rule without building the model. Do not inline it back.
    self.expects_smaps_concat = resolve_expects_smaps_concat(
        backbone_type=backbone_type,
        condition_with_smaps=self.condition_with_smaps,
    )
    backbone_in_channels = in_channels * 2 if self.expects_smaps_concat else in_channels
    # PUBLISHED, not just consumed. ``self.in_channels`` above is the BARE
    # measurement width -- what the validation sampler re-enters with and
    # what the concat gate in ``forward`` keys on. It is NOT the width the
    # backbone sees on the training path, where the strategy pre-concatenates
    # and arrives at ``2 * in_channels``. Both are legitimate inputs to
    # ``forward``; only this one describes the tensor the debug snapshot
    # names ``model_input``, so the model-input contract
    # (``infrastructure/training/model_input_contract.py``) reads THIS
    # attribute first. Without it the contract compared a 16-channel
    # ``model_input`` against ``in_channels=8`` and reported a mismatch on
    # every smaps-conditioned cold-diffusion arm -- a diagnostic crying wolf
    # across most of the cohort, which is how a check gets muted rather than
    # read.
    # The reference is excluded: ``forward`` concatenates it after the
    # ``model_input`` this attribute describes, so only the build adds it.
    self.backbone_in_channels = backbone_in_channels
    # Geometry planes join after the reference and the entry transform, as
    # (plane, 0) complex pairs, so they widen the build but not the published
    # model-input width above.
    self.kspace_geometry_planes = (
        () if backbone_type in self._GEOMETRY_EXEMPT_BACKBONES else geometry_planes
    )
    self.kspace_geometry_channels = len(self.kspace_geometry_planes)
    # pe_gap's rule follows the declared mask family (an off-grid process has no line
    # axis) unless the arm declares the pre-change column rule.
    self._geometry_line_dim = (
        None
        if not self.kspace_geometry_channels
        else geometry_line_dim(
            self._pe_gap_rule_setting,
            None
            if getattr(self.kspace_process, "degrades_off_grid", False)
            else self.kspace_process.line_dim,
        )
    )
    stamp_geometry_rule(
        self,
        self.kspace_geometry_planes,
        self._geometry_line_dim,
        setting=self._pe_gap_rule_setting,
    )
    geometry_width = 2 * self.kspace_geometry_channels
    # A pure-k-space complex_unet takes the planes as a per-bin gain: as input
    # channels they are a measurement-independent k-space term, which is the
    # centre dot and centre-row line in its output (KSpaceGeometryGain).
    if self.kspace_geometry_channels and backbone_type == "complex_unet" and force_pure_kspace:
        kwargs["kspace_geometry_gain_planes"] = self.kspace_geometry_channels
        geometry_width = 0

    # #1359: one real channel is one complex coil with a zero imaginary part.
    # The backbone is built at that complex width; the bridge zero-pads the
    # input and truncates the output back to the declared ``out_channels``.
    built_in_channels = (
        backbone_in_channels + 1 if backbone_in_channels == 1 else backbone_in_channels
    )
    built_out_channels = out_channels + 1 if out_channels == 1 else out_channels
    unet_config = UNetConfig(
        # noisy + smaps when conditioning enabled, the source reference, geometry
        in_channels=built_in_channels + self.reference_channels + geometry_width,
        out_channels=built_out_channels,  # Output image channels
        features=features,
        depth=num_layers,
        attention_type=attn_enum,
        use_attention=attn_enum is not AttentionType.NONE,
        time_dim=time_embedding_dim,
        # Defaults for robustness
        norm_type=norm_enum,
        block_type=block_enum,
        use_residual=True,
    )

    if not fourier_bridge_built(backbone_type, force_pure_kspace=force_pure_kspace):
        # PureKSpaceUNet has no attention seam and no bridge; attention_plan refused all but none.
        # Phase 5: Pass config-driven reflect padding parameter
        num_bottleneck_reflect_pad_layers = kwargs.get("reflect_padding_bottleneck_layers", 2)
        self.backbone = PureKSpaceUNet(
            in_channels=backbone_in_channels + self.reference_channels + geometry_width,
            out_channels=out_channels,
            features=features,
            time_embedding_dim=time_embedding_dim,
            num_bottleneck_reflect_pad_layers=num_bottleneck_reflect_pad_layers,
        )
    else:
        # For all other backbones (or unet in bridge mode), use the unified network.
        # FourierBridgeNetwork handles strict validation of backbone_type.
        self.backbone = FourierBridgeNetwork(
            unet_config,
            backbone_type=backbone_type,
            force_pure_kspace=force_pure_kspace,
            time_embedding_dim=time_embedding_dim,
            backbone_node=backbone_node,
            phase_encode_axis=phase_encode_axis,
            attention_type=attention_type,
            planned_attention=plan,
            output_channels=out_channels,
            input_channels=in_channels,
            legacy_rep_fusion=legacy_rep_fusion,
            kspace_log_scaled=kspace_log_scaled,
            geometry_channels=geometry_width,
            seat_plan=self.seat_plan,
            network_log_scale=self.network_log_scale,
            **({} if use_complex_conv is None else {"use_complex_conv": use_complex_conv}),
            **kwargs,
        )

"""``KSpaceColdDiffusionGenerator.__init__`` stage: attention plan, kwargs defects, seat plan."""

import logging

import torch

from spectramr.config.schemas.child_node import (
    DEFAULT_BACKBONE_TYPE,
)
from spectramr.models.blocks.attention_plan import (
    SEAM_REAL,
    AttentionRefusal,
    attention_plan,
    attention_seam,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    NETWORK_LOG_SCALE_MATCHED_KEY,
    NETWORK_UNITS_MARKER_PREFIX,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
    network_seat_plan,
)
from spectramr.models.generators.option_parsing import parse_enum_option
from spectramr.models.reconstruction.unet import AttentionType, BlockType, NormalizationType

logger = logging.getLogger(__name__)


def build_plan(
    self,
    out_channels,
    base_channels,
    num_layers,
    attention_type,
    use_complex_conv,
    acceleration_config,
    kspace_log_scaled,
    phase_encode_axis,
    backbone_node,
    kwargs,
):

    # [ARCHITECT IMPLEMENTATION] Fourier Bridge Integration
    # We replace the manual U-Net construction with the Fourier Bridge.

    # One owner decides which attention this arm builds, where, and whether the bridge
    # attention is built; an undeclared attention_type plans ``none``.
    plan = attention_plan(
        kwargs.get("backbone_type", DEFAULT_BACKBONE_TYPE),
        attention_type,
        force_pure_kspace=bool(kwargs.get("force_pure_kspace", False)),
        use_complex_conv=bool(use_complex_conv),
        out_channels=out_channels,
    )
    # A refusal is raised after backbone_kwargs_defects, which judges the arm first.
    attention_type = plan.attention

    # Configure backbone
    # features list: [base, base*2, base*4...]
    features = tuple(base_channels * (2**i) for i in range(num_layers))

    # An unknown option raises: degrading to GROUP / STANDARD would train a different network
    # than the YAML declares (non-negotiable 3).
    norm_enum = parse_enum_option(NormalizationType, kwargs.get("norm_type", "group"), "norm_type")
    block_enum = parse_enum_option(BlockType, kwargs.get("block_type", "standard"), "block_type")

    # backbone_type x model_kwargs legality has one owner, which the audit also
    # runs on the frozen config (#2047). It sits before EITHER backbone branch:
    # the ``force_pure_kspace and backbone_type == 'unet'`` branch below builds
    # PureKSpaceUNet directly and never constructs the bridge.
    legacy_rep_fusion = bool(kwargs.pop("legacy_rep_fusion", False))
    # The audit hands over the acquisition beside model_kwargs; the constructor holds it in
    # named parameters, so it is added back for the seat rules that judge it.
    declared = {
        **kwargs,
        # Only the attention-kwargs rule needs the resolved attention_type.
        **({"attention_type": attention_type} if "kan_dual_domain_kwargs" in kwargs else {}),
        **({} if acceleration_config is None else {"acceleration_config": acceleration_config}),
        **({} if phase_encode_axis is None else {"phase_encode_axis": phase_encode_axis}),
        **({} if kspace_log_scaled is None else {"kspace_log_scaled": kspace_log_scaled}),
        **({} if backbone_node is None else {"backbone": backbone_node.model_dump()}),
    }
    defects = backbone_kwargs_defects(
        declared if use_complex_conv is None else {**declared, "use_complex_conv": use_complex_conv}
    )
    if defects:
        raise ValueError(defects[0])
    if isinstance(plan, AttentionRefusal):
        raise ValueError(plan.reason)
    self.attention_plan = plan
    #: The bridge's seats, outermost first, from the declaration the defects judged.
    self.seat_plan = network_seat_plan(declared)

    force_pure_kspace = kwargs.pop("force_pure_kspace", False)
    backbone_type = kwargs.pop("backbone_type", DEFAULT_BACKBONE_TYPE)
    self.backbone_type = backbone_type
    seam = attention_seam(
        backbone_type,
        force_pure_kspace=bool(force_pure_kspace),
        use_complex_conv=bool(use_complex_conv),
    )
    # Only the real UNet reads UNetConfig's attention; every other seam builds its own.
    attn_enum = AttentionType(plan.block if seam == SEAM_REAL else "none")
    # Both seat knobs are read once, by network_seat_plan above.
    kwargs.pop("network_log_compress", None)
    kwargs.pop("network_kspace_units", None)
    # Changes no parameter shape, so the value travels as a marker, "none" included.
    self.register_buffer(NETWORK_UNITS_MARKER_PREFIX + self.network_kspace_units, torch.ones(1))
    self.register_load_state_dict_pre_hook(self._refuse_other_network_units)
    self.network_log_scale = str(kwargs.pop("network_log_scale", "unmatched"))
    if self.network_log_scale == "matched":
        self.register_buffer(NETWORK_LOG_SCALE_MATCHED_KEY, torch.ones(1))
    self.register_load_state_dict_pre_hook(self._refuse_other_network_log_scale)
    return (
        attention_type,
        attn_enum,
        backbone_type,
        block_enum,
        features,
        force_pure_kspace,
        legacy_rep_fusion,
        norm_enum,
        plan,
    )

"""``FourierBridgeNetwork.__init__`` stages: head, backbone."""

import logging

from spectramr.models.construction.child_builder import build_child
from spectramr.models.generators.backbone_builders import (
    BackboneBuildContext,
    build_backbone,
)
from spectramr.models.generators.backbone_capabilities import (
    backbone_capabilities,
    backbone_reads_timestep,
)
from spectramr.models.generators.backbone_slot import COMPLEX_UNET_BOUND
from spectramr.models.generators.bridge_seats import (
    SEAT_IMAGE,
    bridge_seat_plan,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    VALID_OUTPUT_RESIDUALS,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.seat_facts import (
    bridge_seat_facts,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.channel_adapter import (
    ChannelAdapter,
)

logger = logging.getLogger(__name__)


def build_head(
    self,
    config,
    backbone_type,
    force_pure_kspace,
    output_channels,
    input_channels,
    legacy_rep_fusion,
    kspace_log_scaled,
    output_residual,
    seat_plan,
    backbone_kwargs,
):
    self.config = config
    self.output_channels = output_channels or config.out_channels
    self.force_pure_kspace = force_pure_kspace
    self.kspace_log_scaled = bool(kspace_log_scaled)
    self.kspace_log_scaled_declared = kspace_log_scaled is not None
    #: The seats ``forward`` opens in order and closes in reverse; ``bridge_seat_plan``
    #: owns the decision and its refusals.
    self.seat_plan = (
        bridge_seat_plan(
            "none",
            force_pure_kspace,
            False,
            self.kspace_log_scaled,
            False,
            bridge_seat_facts(backbone_type),
            sigma_source="none",
        )
        if seat_plan is None
        else tuple(seat_plan)
    )
    if (SEAT_IMAGE in self.seat_plan) == bool(force_pure_kspace):
        raise ValueError(
            f"seat_plan={self.seat_plan} disagrees with force_pure_kspace={force_pure_kspace}: "
            "the image seat is open exactly when the backbone runs in the image domain."
        )
    if kspace_log_scaled is None and not force_pure_kspace:
        logger.warning(
            "FourierBridgeNetwork(backbone_type=%r) built without kspace_log_scaled: "
            "the image-domain backbone will see ifft of the k-space as given. Build "
            "through ModelBuilder, or pass kspace_log_scaled from data.processing.",
            backbone_type,
        )
    self.backbone_type = backbone_type
    caps = backbone_capabilities(backbone_type)
    self.coil_agnostic = caps is not None and caps.coil_agnostic
    self.reads_measurement = caps is not None and caps.reads_measurement
    if self.coil_agnostic and legacy_rep_fusion:
        raise ValueError(
            f"backbone_type={backbone_type!r} is coil-agnostic; a legacy rep_fusion checkpoint "
            "layout pins the coil count and cannot resume into it."
        )
    if output_residual not in VALID_OUTPUT_RESIDUALS:
        raise ValueError(
            f"output_residual={output_residual!r} is unknown. "
            f"Valid: {list(VALID_OUTPUT_RESIDUALS)}."
        )
    self.output_residual = output_residual
    # Feature domain fed to the backbone: k-space when we skip the entry
    # iFFT (pure-k-space mode), image otherwise. This is the SSOT that the
    # domain-aware attention blocks consume — derived here, never a YAML
    # knob of its own (no unread-knob surface, pitfall #15).
    self.feature_domain = "kspace" if force_pure_kspace else "image"

    # Repetition fusion exists only when the arm declares ``num_repetitions``
    # (#1359). An unused module used to be built on every bridge, and the
    # validation fallback in ``mixins/kspace.py`` fused through its untrained
    # weights. Sized from the declaration, at the declared real width.
    from spectramr.models.blocks.pseudo_3d_kspace import RepetitionFusion

    self.input_channels = input_channels or config.in_channels
    # A source-contrast reference is prepended before the target (``prepend_reference``)
    # and is log-compressed like it, so both sit ahead of any S-map spectra.
    self.reference_channels = int(backbone_kwargs.get("reference_channels", 0) or 0)
    declared_reps = backbone_kwargs.get("num_repetitions")
    self.rep_fusion_declared = declared_reps is not None
    if self.rep_fusion_declared:
        self.rep_fusion = RepetitionFusion(channels=self.input_channels, num_reps=declared_reps)
    elif legacy_rep_fusion:
        # Same shape and registration slot as before #3363: ZeRO restores optimizer
        # state by flat position, so the pre-#3363 parameter list must be rebuilt
        # exactly. Never called (rep_fusion_declared is False).
        self.rep_fusion = RepetitionFusion(channels=config.in_channels, num_reps=18)
    else:
        self.rep_fusion = None

    # The backbone's declared caps decide whether t reaches it (one owner).
    self.reads_timestep = backbone_reads_timestep(backbone_type)


def build_backbone_stage(
    self,
    config,
    backbone_type,
    time_embedding_dim,
    geometry_channels,
    backbone_node,
    phase_encode_axis,
    backbone_kwargs,
):

    # Select backbone architecture
    # Prepare kwargs by removing explicit args to avoid collision
    common_filtered_keys = ["dropout", "img_size", "image_size"]
    base_clean_kwargs = {k: v for k, v in backbone_kwargs.items() if k not in common_filtered_keys}

    # ``kspace_feature_norm`` and the radial-band-token knobs are gated by
    # :func:`backbone_kwargs_defects`, which runs before EITHER backbone branch;
    # a gate sited here missed the PureKSpaceUNet one entirely. A direct caller
    # of this class is a Python caller, not a config, and carries its own kwargs.
    if backbone_type != "complex_unet":
        base_clean_kwargs.pop("kspace_feature_norm", None)

    # Standardize image_size from kwargs if present
    img_size = backbone_kwargs.get("img_size") or backbone_kwargs.get("image_size") or (256, 256)

    if self.force_pure_kspace:  # noqa: SIM102
        # Force complex convolutions for backbones that support it (UNet, NAFNet, SwinDiffRec, MambaUNet)
        # unless explicitly disabled by user (which would be weird for pure kspace but allowed?)
        # Let's default to True.
        if "use_complex_conv" not in base_clean_kwargs:
            base_clean_kwargs["use_complex_conv"] = True

    context = dict(  # noqa: C408
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        features=tuple(config.features),
        img_size=tuple(img_size) if isinstance(img_size, (tuple, list)) else (img_size, img_size),
        feature_domain=self.feature_domain,
        # The contrast embedding is built at ``time_embedding_dim`` while a transformer
        # backbone runs at its own ``dim``, and the backbones gated conditioning on those
        # two being equal -- structurally false, so the FiLM silently never fired.
        contrast_emb_dim=time_embedding_dim,
        kspace_log_scaled=self.kspace_log_scaled,
        # A prepended reference is compressed k-space too and leads the stack.
        kspace_channels=self.input_channels
        + int(backbone_kwargs.get("reference_channels", 0) or 0),
        # Appended after the entry transform (see forward), so a stem keeps them out of its FFT.
        geometry_channels=int(geometry_channels),
        time_embedding_dim=time_embedding_dim,
        config=config,
        declared_img_size=img_size,
        use_complex_conv=bool(backbone_kwargs.get("use_complex_conv")),
        phase_encode_axis=phase_encode_axis,
        dc_weight=float(backbone_kwargs.get("dc_weight", 1.0)),
        reference_channels=int(backbone_kwargs.get("reference_channels", 0) or 0),
        forwarded_complex_conv=base_clean_kwargs.get("use_complex_conv"),
        bound={k: base_clean_kwargs[k] for k in COMPLEX_UNET_BOUND if k in base_clean_kwargs},
    )
    if backbone_node is not None:
        self.backbone = build_child(type(self), "backbone", backbone_node, forced=context)
    else:
        self.backbone = build_backbone(backbone_type, BackboneBuildContext(**context))

    # ✅ Create channel adapter for flexible input handling
    # Initialized on first forward pass when we know input channels
    self.channel_adapter: ChannelAdapter | None = None
    self._channel_adapter_initialized = False

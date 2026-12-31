"""The dual-domain Fourier bridge network."""

import logging
from collections.abc import Mapping
from typing import ClassVar

from torch import nn

from spectramr.config.schemas.child_node import (
    ChildNode,
)
from spectramr.models.blocks.attention_plan import (
    AttentionPlan,
)
from spectramr.models.child_slots import ChildSlot
from spectramr.models.generators.backbone_slot import BACKBONE_SLOT
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    VALID_NETWORK_LOG_SCALES,
)
from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge import (
    build,
    build_attention,
    forward_prepare,
    measurement,
    seats,
)
from spectramr.models.interfaces.bottleneck import (
    BottleneckLayout,
    delegated_bottleneck,
)
from spectramr.models.reconstruction.unet import UNetConfig

logger = logging.getLogger(__name__)


class FourierBridgeNetwork(nn.Module):
    """
    Dual-Domain Bridge Network.

    Bridging the inductive bias gap by:
    1. Transforming K-Space -> Image Space (iFFT)
    2. applying CNN in Image Space (Local features)
    3. Transforming Image Space -> K-Space (FFT)
    """

    #: Read from the backbone's registration in ``__init__``; the class default covers a
    #: bridge built without it.
    coil_agnostic: bool = False
    reads_measurement: bool = False

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {"backbone": BACKBONE_SLOT}

    def __init__(
        self,
        config: UNetConfig,
        backbone_type: str = "unet",
        force_pure_kspace: bool = False,
        time_embedding_dim: int = 256,
        output_channels: int | None = None,
        input_channels: int | None = None,
        legacy_rep_fusion: bool = False,
        kspace_log_scaled: bool | None = None,
        geometry_channels: int = 0,
        output_residual: str = "none",
        seat_plan: tuple[str, ...] | None = None,
        planned_attention: AttentionPlan | None = None,
        backbone_node: ChildNode | None = None,
        phase_encode_axis: int | None = None,
        network_log_scale: str = "unmatched",
        **backbone_kwargs,
    ):
        """
        Args:
            kspace_log_scaled (bool | None): Whether the k-space input is
                ``log1p``-compressed. When True and the backbone runs in the image
                domain, the k-space channels are decompressed before the entry
                ``ifft2c`` and the prediction recompressed after the exit
                ``fft2c``, so the backbone sees an image rather than
                ``ifft(log1p|k|)``. ``ModelBuilder`` injects it from
                ``data.processing``; ``None`` (direct construction) applies no transform
                and is logged, since it is correct only for uncompressed k-space.
            output_channels (int | None): Declared output width. Set when the
                generator lifted a real channel to a complex pair (#1359); the
                output is cut back to it. ``None`` means ``config.out_channels``.
            input_channels (int | None): Declared real input width, the width the
                repetition fusion sees. ``None`` means ``config.in_channels``.
            legacy_rep_fusion (bool): Build the pre-#3363 unused ``rep_fusion`` so a
                checkpoint written with it resumes. Set by the resume path from the
                checkpoint's keys (``checkpointing.legacy_layout``), never by an arm.
            seat_plan (tuple[str, ...] | None): The seats ``forward`` opens, outermost
                first, from :func:`network_seat_plan`. ``None`` (direct construction)
                plans the bridge with no noise-unit or log1p seat.
            planned_attention (AttentionPlan | None): The generator's
                :func:`attention_plan`. ``None`` (direct construction) plans it here
                from the same arguments.
            network_log_scale (str): One of ``VALID_NETWORK_LOG_SCALES``; ``matched`` puts the
                S-map spectra and the prediction on the compressed coils' scale.
        """
        super().__init__()
        if network_log_scale not in VALID_NETWORK_LOG_SCALES:
            raise ValueError(
                f"network_log_scale={network_log_scale!r} is unknown. "
                f"Valid: {list(VALID_NETWORK_LOG_SCALES)}."
            )
        self.network_log_scale = network_log_scale
        build.build_head(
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
        )
        build.build_backbone_stage(
            self,
            config,
            backbone_type,
            time_embedding_dim,
            geometry_channels,
            backbone_node,
            phase_encode_axis,
            backbone_kwargs,
        )
        build_attention.build_attention(
            self, config, backbone_type, force_pure_kspace, planned_attention, backbone_kwargs
        )

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list,
        unexpected_keys: list,
        error_msgs: list,
    ) -> None:
        """Drop checkpoint keys of a conditional module this arm does not build.

        ``rep_fusion`` (#1359) and the bridge attention on a one-coil arm: each dropped
        key is logged by name rather than failing the strict load. The reverse case, a
        checkpoint missing the bridge attention this arm builds, is refused by
        :meth:`KSpaceColdDiffusionGenerator.load_state_dict`.
        """
        if self.phase_safe_attention is None:
            stale_attn = [k for k in state_dict if k.startswith(prefix + "phase_safe_attention.")]
            for key in stale_attn:
                del state_dict[key]
            if stale_attn:
                logger.warning(
                    "[FourierBridgeNetwork] ignoring %d checkpoint key(s) for the bridge attention "
                    "this arm does not build (%s): %s",
                    len(stale_attn),
                    self.phase_safe_attention_record["reason"],
                    ", ".join(stale_attn),
                )
        if self.rep_fusion is None:
            stale = [k for k in state_dict if k.startswith(prefix + "rep_fusion.")]
            for key in stale:
                del state_dict[key]
            if stale:
                logger.warning(
                    "[FourierBridgeNetwork] ignoring %d checkpoint key(s) for the unused "
                    "rep_fusion module (this arm declares no num_repetitions): %s",
                    len(stale),
                    ", ".join(stale),
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def bottleneck_module(self) -> nn.Module:
        """The backbone's declared bottleneck (``models.interfaces.bottleneck``)."""
        return delegated_bottleneck(self, self.backbone).bottleneck_module()

    def bottleneck_layout(self) -> BottleneckLayout:
        """The backbone's declared bottleneck layout."""
        return delegated_bottleneck(self, self.backbone).bottleneck_layout()

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Forward the request to the wrapped backbone.

        Raises rather than degrading when the selected backbone has no
        implementation (non-negotiable 3 / pitfall #9): gradient checkpointing is
        a *memory* claim, and an arm that asked for it and silently did not get
        it OOMs later with no indication of why. Callers who want the arm to run
        without it must say so with ``enable_checkpointing: false``.

        Args:
            enable: Whether the backbone should checkpoint its blocks.

        Raises:
            NotImplementedError: If the configured backbone cannot checkpoint.
        """
        setter = getattr(self.backbone, "set_grad_checkpointing", None)
        if setter is None:
            raise NotImplementedError(
                f"backbone_type={self.backbone_type!r} "
                f"({type(self.backbone).__name__}) does not implement "
                "set_grad_checkpointing, so optimization.gradient."
                "enable_checkpointing cannot be honored. Use "
                "backbone_type='complex_unet', or set enable_checkpointing: "
                "false for this arm."
            )
        setter(enable)

    _linear_kspace = measurement._linear_kspace
    _compressed_coils = measurement._compressed_coils
    _restore_input_scale = staticmethod(measurement._restore_input_scale)
    _measured_coil_count = measurement._measured_coil_count
    _encoded_coils = measurement._encoded_coils
    _linear_measurement = measurement._linear_measurement
    _backbone_named_kwargs = measurement._backbone_named_kwargs
    _apply_seat = seats._apply_seat
    _undo_seat = seats._undo_seat
    _open_seat = staticmethod(seats._open_seat)
    _close_seat = staticmethod(seats._close_seat)
    seat_sequence = seats.seat_sequence
    network_kspace_units = property(seats.network_kspace_units)
    network_log_compress = property(seats.network_log_compress)
    applied_record = seats.applied_record
    forward = forward_prepare.forward

    def to(self, *args: object, **kwargs: object) -> "FourierBridgeNetwork":
        """Override `to()` to handle channel adapter device transfer."""
        result = super().to(*args, **kwargs)
        # Move channel adapter to the same device if it exists
        if self.channel_adapter is not None:
            self.channel_adapter = self.channel_adapter.to(*args, **kwargs)
        return result

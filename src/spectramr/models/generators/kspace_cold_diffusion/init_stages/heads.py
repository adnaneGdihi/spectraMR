"""``KSpaceColdDiffusionGenerator.__init__`` stage: pre-DC flags, band gain, passthrough, attention binding."""

import logging
from typing import Any

import torch

from spectramr.models.blocks.radial_band_gain import DEFAULT_MAX_LOG_GAIN, RadialBandGain

logger = logging.getLogger(__name__)


def build_heads(self, backbone_owns_dc, inner, kwargs):
    #: The process's guaranteed ACS core by (shape, device): the anchor box everywhere.
    self._anchor_cores: dict[tuple[int, int, str], torch.Tensor] = {}
    # A DC-owning backbone has already pinned the measured bins when ``x_pre_dc`` is
    # captured, and a backbone may decline the readout; decided by config, so the same
    # on every rank.
    self.exposes_pre_dc = not backbone_owns_dc and bool(
        getattr(type(inner), "exposes_pre_dc", True)
    )
    self.last_backbone_output: torch.Tensor | None = None
    self.last_backbone_projected: torch.Tensor | None = None
    self.sense_projection_bypassed: bool = False
    #: ``(fraction, mean overshoot)`` of the output clamp on the last training forward.
    self.last_clip_stats: tuple[torch.Tensor, torch.Tensor] | None = None

    # [DC PASSTHROUGH] Hardcoded centre-patch skip-connect.
    # The CNN should not be reconstructing the DC bin (or its
    # immediate neighbours) — those frequencies are determined by
    # the measurement and dominate k-space magnitude by 5+ decades,
    # producing the "white spot" centre-blob failure mode that
    # AdaptiveDataConsistency only mitigates after extensive
    # training. Specifying a patch size > 0 routes that region
    # around the CNN entirely. ``None`` / size 0 disables.
    # See docs/validation_image_audit.rst for the diagnosis.
    # [RADIAL BAND GAIN] Opt-in phase-exact per-annulus magnitude correction,
    # applied to the model's own k-space output before it is captured as
    # ``x_pre_dc``. Off unless an arm declares a band count, and identity at
    # initialisation when on, so the control's numbers are reproducible with
    # the mechanism built. The measured deficit it targets is the decoder's
    # 2^-(up_steps) radial attenuation (#2117), which no attention type can
    # correct because every one of them is gain-bounded.
    band_cfg = kwargs.get("radial_band_gain_bands")
    if band_cfg is None or int(band_cfg) == 0:
        self.radial_band_gain = None
    else:
        bands = int(band_cfg)
        if bands < 2:
            raise ValueError(
                "radial_band_gain_bands must be 0 (disabled) or >= 2, got "
                f"{bands}. One annulus is a global scalar wearing a band's "
                "name, and nothing downstream would distinguish the two."
            )
        self.radial_band_gain = RadialBandGain(
            n_bands=bands,
            time_embed_dim=int(kwargs.get("radial_band_gain_time_embed_dim", 0) or 0),
            max_log_gain=float(kwargs.get("radial_band_gain_max_log", DEFAULT_MAX_LOG_GAIN)),
        )

    passthrough_cfg = kwargs.get("dc_passthrough_center_size")
    if passthrough_cfg is None or passthrough_cfg == 0:
        self._dc_passthrough_size: tuple[int, int] | None = None
    else:
        if isinstance(passthrough_cfg, (list, tuple)):
            if len(passthrough_cfg) != 2:
                raise ValueError(
                    f"dc_passthrough_center_size must be int or 2-tuple, got {passthrough_cfg!r}"
                )
            self._dc_passthrough_size = (
                int(passthrough_cfg[0]),
                int(passthrough_cfg[1]),
            )
        else:
            s = int(passthrough_cfg)
            self._dc_passthrough_size = (s, s)
        if any(d < 1 for d in self._dc_passthrough_size):
            raise ValueError(
                "dc_passthrough_center_size dimensions must be >= 1, "
                f"got {self._dc_passthrough_size}"
            )

    # Filled when the optimizer builds its groups; train.py stamps it into provenance.
    self.kan_param_group_record: dict[str, Any] | None = None

    # Bind attention blocks now that all sub-modules are registered.
    # Must happen at the end of __init__ (not lazily in forward) so that
    # set_current_smaps() works correctly before the first forward pass.
    self._bind_attention_blocks_to_self()

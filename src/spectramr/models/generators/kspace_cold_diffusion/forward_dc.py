"""``KSpaceColdDiffusionGenerator.forward`` stage: apply_dc."""

import logging

import torch

from spectramr.infrastructure.physics.data_consistency import (
    dc_passthrough_center_patch,
)
from spectramr.infrastructure.physics.dc_mask import target_channels
from spectramr.models.diffusion.reverse_training import (
    operators_in_training,
    train_through_call_operators,
)

logger = logging.getLogger(__name__)


def apply_dc(self, generator_dc, kwargs, x_out):

    # Both mechanisms below read `kspace_measured` and both used to skip in
    # silence without it, turning declared physics into a facade. Check once,
    # here, before either can no-op; the docstring says which apply in which mode.
    self._assert_measurement_reaches_declared_mechanisms(kwargs, x_out, generator_dc)

    # Train equals sample: the sampler's per-call pipeline replaces DC, passthrough and clip.
    if generator_dc and operators_in_training(self):
        x_out = train_through_call_operators(self, x_out, kwargs)
        generator_dc = False

    # The measurement and mask the DC layer pinned, so the output clamp below leaves them alone.
    dc_support: tuple[torch.Tensor, torch.Tensor] | None = None
    # [PHYSICS INTEGRATION] Apply Data Consistency if enabled and inputs provided
    if self.dc_layer is not None and generator_dc:
        mask = kwargs.get("mask")
        measured_kspace = kwargs.get("kspace_measured")

        if mask is not None and measured_kspace is not None:
            # 1. Type Alignment: Convert real-stacked to complex if prediction is complex
            if torch.is_complex(x_out) and not torch.is_complex(measured_kspace):
                # Interleave real/imag channels to complex
                B_m, C_m, H_m, W_m = measured_kspace.shape  # noqa: N806, RUF059
                real = measured_kspace[:, 0::2, ...]
                imag = measured_kspace[:, 1::2, ...]
                measured_kspace = torch.complex(real, imag)

            # 3. Channel Alignment: Match target prediction channels
            # [CROSS-CONTRAST FIX] In cross-contrast mode, kspace_measured is
            # [Source_T1, Target_T2] concatenated. The model predicts only the
            # Target-contrast channels, so we must take the LAST N channels
            # (Target) not the first N (Source) to enforce correct DC.
            # For single-contrast, shapes already match → this branch is a no-op.
            measured_kspace = target_channels(measured_kspace, x_out.shape[1])
            mask = target_channels(mask, x_out.shape[1])

            # [STABILIZATION] Rely on sampling mask and Soft DC for center consistency
            # Manual acs_mask replacement causes sharp k-space edges and square artifacts.
            acs_mask = None

            # 4. Final Projection
            #
            # The domain is a property of this class, not of the shapes in
            # front of it: ``FourierBridgeNetwork`` returns k-space on BOTH
            # branches -- ``force_pure_kspace`` only decides whether the exit
            # ``fft2c`` is skipped because the features already are k-space.
            # So ``is_kspace_domain=True`` is unconditional, and a shape
            # mismatch is a misalignment to report rather than a domain to
            # infer (#2147).
            if x_out.shape != measured_kspace.shape:
                raise ValueError(
                    "[KSpaceColdDiffusionGenerator] data consistency is declared "
                    f"(dc_method={self.dc_method!r}) but the prediction "
                    f"{tuple(x_out.shape)} and the measurement "
                    f"{tuple(measured_kspace.shape)} do not align, so the layer "
                    "cannot be applied. This used to skip DC in silence, which "
                    "trains an arm without the physics it declared. The known "
                    "trigger is a genuine 5-D volume: x_out is restored to "
                    "[B, C, H, W, D] above while kspace_measured stays flattened "
                    "to [B*D, C, H, W]. Flatten the measurement the same way, or "
                    "set use_dc: false if this arm is meant to run without DC."
                )
            # Called once, unguarded. Every dc_method this generator can build
            # accepts both kwargs, so a `except TypeError` fallback could only
            # ever be entered by a TypeError raised INSIDE a layer's forward --
            # and its retry drops `is_kspace_domain`, whose default is False on
            # 6 of the 7. Measured on [1,2,16,16]: the flagged and unflagged
            # results differ by 0.42 (soft), 0.71 (adaptive), 1.00
            # (noise_adaptive), 1.27 (hard, the cohort's method) and 0.62
            # (kan_adaptive) relative max.
            x_out = self.dc_layer(
                x_out,
                measured_kspace,
                mask,
                acs_mask=acs_mask,
                is_kspace_domain=True,
                **self._dc_noise_kwargs(
                    kwargs.get("measurement_noise_sigma"), measured_kspace.shape[0]
                ),
            )
            dc_support = (measured_kspace, mask)

            if not hasattr(self, "_dc_notified") or not self._dc_notified:
                logger.info(
                    f"🧲 [DC VERIFY] Applied DC: x_out={x_out.shape}, measured={measured_kspace.shape}, mask={mask.shape}"
                )
                self._dc_notified = True

    # [DC PASSTHROUGH] Deterministic centre-patch skip-connect, run
    # AFTER the (possibly learned) data-consistency layer. This is
    # the last operation in k-space before returning — anything that
    # AdaptiveDC, SoftDC, or the CNN proposed at the centre patch is
    # hard-overwritten by the measurement at sampled bins. Unsampled
    # bins inside the patch keep their CNN-predicted value.
    if self._dc_passthrough_size is not None and generator_dc:
        _measured = kwargs.get("kspace_measured")
        _mask = kwargs.get("mask")
        missing = [k for k, v in (("kspace_measured", _measured), ("mask", _mask)) if v is None]
        if missing:
            raise ValueError(
                "[KSpaceColdDiffusionGenerator] dc_passthrough_center_size is declared and "
                f"generator_dc is on, but the forward received no {' and no '.join(missing)}, "
                "so the centre patch would be left unpinned in silence. Pass both, or pass "
                "`generator_dc=False` when the caller applies the passthrough itself."
            )
        x_out = dc_passthrough_center_patch(x_out, _measured, _mask, self._dc_passthrough_size)
    return dc_support, generator_dc, x_out

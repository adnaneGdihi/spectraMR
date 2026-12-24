"""``FourierBridgeNetwork.forward`` stage: attention, seats out, restore."""

import logging

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.models.blocks.attention_domains import (
    complex_to_interleaved,
)

logger = logging.getLogger(__name__)


def finish_forward(
    self,
    image_output,
    image_space_complex,
    input_is_5d,
    input_was_complex,
    kspace_complex,
    original_shape,
    seats,
    units_sigma,
):

    # Phase-safe dual attention refines the BACKBONE's prediction
    # (``image_output``), using an image-domain query for guidance.
    #
    # ``PhaseSafeDualAttention`` returns ``x_kspace + gamma * out`` with
    # ``gamma`` initialised to 0, so whatever is passed as ``x_kspace`` (its
    # value + residual base) is what the model emits at initialisation and
    # what dominates early training. Two requirements, both load-bearing for
    # avoiding the centre "DC blob" artefact (smoke triage of
    # experiment_11_kspace_cold_diffusion, 2026-05-26):
    #
    #   1. ``x_kspace`` MUST be the backbone prediction ``image_output`` —
    #      NOT the raw input k-space. Passing the input k-space there made
    #      the model an identity passthrough of the undersampled input
    #      (whose IFFT is a bright DC blob) and discarded the backbone output
    #      entirely — it only steered the attention weights via the query.
    #      This now matches the no-attention path (``= image_output``).
    #   2. The query ``x_image`` MUST be genuine image-domain data. Under
    #      ``force_pure_kspace`` the (misnamed) ``image_space_complex`` is
    #      STILL k-space, so it is ``ifft2c``-ed here; otherwise it is
    #      already the spatial-domain inverse FFT.
    attentioned_output = image_output
    if self.phase_safe_attention is not None:
        # The query is the image of LINEAR k-space; the value and residual stay image_output.
        spatial_complex = (
            ifft2c(self._linear_kspace(kspace_complex))
            if self.force_pure_kspace
            else image_space_complex
        )
        if self.reference_channels and spatial_complex.dim() == 4:
            # A prepended source contrast leads the stack; guide with the target's coils.
            spatial_complex = spatial_complex[:, self.reference_channels // 2 :]
        if torch.is_complex(spatial_complex):
            # Interleaved [R1,I1,R2,I2,...], the layout this module and
            # ``PhaseSafeDualAttention`` (which reads ``0::2``/``1::2``)
            # both use. A blocked [Re...,Im...] stack truncates to the value
            # width by keeping every real part and dropping every imaginary
            # one, which halves the guidance without changing a shape.
            guidance = complex_to_interleaved(spatial_complex)
        else:
            guidance = spatial_complex

        # The query projection expects the same stacked-channel count as the
        # value tensor (``image_output``); truncation now drops whole
        # complex pairs rather than splitting real from imaginary.
        if guidance.shape[1] < image_output.shape[1]:
            pad_size = image_output.shape[1] - guidance.shape[1]
            guidance = F.pad(guidance, (0, 0, 0, 0, 0, pad_size), mode="replicate")
        elif guidance.shape[1] > image_output.shape[1]:
            guidance = guidance[:, : image_output.shape[1]]

        # x_kspace=image_output (value + residual base), x_image=guidance
        # (query). At init (gamma=0) this returns image_output, consistent
        # with the no-attention path above.
        attentioned_output = self.phase_safe_attention(image_output, guidance)

    # 4. PHYSICS TRANSFORM: Image Space -> k-Space (skipping if force_pure_kspace)
    # Convert back to complex (Interleaved parsing)
    # Guard against odd-channel inputs (CLAUDE.md #9): the 0::2/1::2
    # slicing of an odd-channel tensor produces a zero-channel imag
    # part, which collapses ``output_complex`` to shape [B, 0, H, W].
    # The downstream ``fft2c`` then raises ``cuFFT_INVALID_SIZE`` —
    # the failure mode that took out four cold-diffusion arms in the
    # 2026-05-10 cluster rerun. Refuse loudly here so the YAML mis-
    # configuration is obvious.
    if attentioned_output.shape[1] % 2 != 0:
        raise ValueError(
            "[KSpaceColdDiffusionGenerator] interleaved Re/Im layout "
            f"requires an even channel count but got {attentioned_output.shape}. "
            "Set in_channels and out_channels to even values (e.g. 2 for a "
            "single complex coil real-stacked)."
        )
    real = attentioned_output[:, 0::2, ...]
    imag = attentioned_output[:, 1::2, ...]
    output_complex = torch.complex(real, imag)

    kspace_prediction = output_complex
    for seat in reversed(self.seat_plan):
        kspace_prediction = self._close_seat(
            seats, seat, self._undo_seat(seat, kspace_prediction, units_sigma)
        )
    if seats:
        # DC, the clamp and the losses read the bridge output in the measurement's units.
        raise RuntimeError(
            f"[FourierBridgeNetwork] seats {seats} were never undone; the prediction would "
            "reach data consistency in the network's units, not the measurement's."
        )

    # Return in same format as input (Stack Real/Imag or Complex)
    # Match the original kspace_input shape

    # Use original_shape[1] to handle both 4D and 5D cases correctly
    original_channels = original_shape[1]  # noqa: F841

    if input_was_complex:
        kspace_out = kspace_prediction
    else:
        # Squeeze trailing singleton dims (TorchIO/3D backbones may add them)
        while kspace_prediction.ndim > 4 and kspace_prediction.shape[-1] == 1:
            kspace_prediction = kspace_prediction.squeeze(-1)
        if kspace_prediction.ndim == 5:
            # Volumetric: flatten depth into batch for conversion, restore below
            kp_B, kp_C, kp_H, kp_W, kp_D = kspace_prediction.shape  # noqa: N806
            kspace_prediction = kspace_prediction.permute(0, 4, 1, 2, 3).reshape(
                kp_B * kp_D, kp_C, kp_H, kp_W
            )
        B_out, C_out, H_out, W_out = kspace_prediction.shape  # noqa: N806
        # Interleave real and imag: [R1, I1, R2, I2, ...]
        kspace_out = torch.stack([kspace_prediction.real, kspace_prediction.imag], dim=2)
        kspace_out = kspace_out.reshape(B_out, C_out * 2, H_out, W_out)

        # Return native out_channels shape — do NOT zero-pad to match input.
        # The loss and validation pipelines handle channel mismatches via
        # truncation (see diffusion.py _extract_and_fix_output).
        # Zero-padding would inject zeros that corrupt ifft_magnitude output.
        expected_out = self.output_channels
        # A coil-agnostic backbone returns every coil it was handed.
        if kspace_out.shape[1] > expected_out and not self.coil_agnostic:
            # Truncate excess channels (e.g. backbone returned more than expected).
            # A lifted single real channel keeps its real part here (#1359).
            kspace_out = kspace_out[:, :expected_out]

    # ✅ Restore 5D shape if input was 5D
    if input_is_5d:
        # kspace_out is (B*D, C, H, W), reshape back to TorchIO format (B, C, H, W, D)
        B, C, H, W, D = original_shape  # noqa: RUF059
        _, C_out, H_out, W_out = kspace_out.shape  # noqa: N806

        # Reshape from (B*D, C_out, H_out, W_out) to (B, D, C_out, H_out, W_out)
        kspace_out = kspace_out.reshape(B, D, C_out, H_out, W_out)

        # Permute from (B, D, C, H, W) to (B, C, H, W, D) [TorchIO format]
        kspace_out = kspace_out.permute(0, 2, 3, 4, 1)

        # Validate spatial dimensions and batch match (channels may differ)
        assert kspace_out.shape[0] == B and kspace_out.shape[-1] == D, (
            f"Output shape {kspace_out.shape} spatial mismatch with input shape {original_shape}"
        )

    return kspace_out

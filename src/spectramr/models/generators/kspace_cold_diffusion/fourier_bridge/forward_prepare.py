"""``FourierBridgeNetwork.forward``: shape handling and the stage calls."""

import logging

import torch

from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge import (
    forward_backbone,
    forward_finish,
)
from spectramr.models.utils.shape_validator import validate_5d_or_4d_tensor

logger = logging.getLogger(__name__)


def forward(
    self,
    kspace_input: torch.Tensor,
    timesteps: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """
    Args:
        kspace_input: (B, C, H, W) or (B, C, D, H, W) - Assumes C=2 (Real, Imag) or C is even.
        timesteps: (B,) time indices.
        **kwargs: Additional arguments (filtered to avoid passing incompatible params to UNet).

    Returns:
        Same shape as input (kspace_input)
    """
    # Real [N, K, H, W] planes the generator built; never forwarded to the backbone.
    geometry = kwargs.pop("geometry", None)
    # Read only by the noise-unit seat; popped so no **kwargs backbone absorbs it.
    units_sigma = kwargs.pop("measurement_noise_sigma", None)

    # ✅ Validate input shape
    input_is_5d_flag, original_shape_check = validate_5d_or_4d_tensor(  # noqa: RUF059
        kspace_input, name="FourierBridgeNetwork input"
    )

    # SAFETY: Squeeze all trailing singleton dimensions to handle TorchIO tensors
    # (B, C, H, W, 1) or (B, C, H, W, 1, 1) -> (B, C, H, W)
    while kspace_input.dim() > 5 or (kspace_input.dim() == 5 and kspace_input.shape[-1] == 1):
        if kspace_input.shape[-1] == 1:
            kspace_input = kspace_input.squeeze(-1)
        else:
            break

    # Store original shape for later restoration
    original_shape = kspace_input.shape

    # Handle both 4D (2D slices) and 5D (3D volumes) inputs
    # [FIX] TorchIO patch_size [H, W, 1] produces 5D tensors with singleton depth.
    # Squeeze singleton depth BEFORE volumetric processing to avoid returning
    # 5D output [B, C, H, W, 1] when the downstream pipeline expects 4D.
    if kspace_input.dim() == 5 and kspace_input.shape[-1] == 1:
        kspace_input = kspace_input.squeeze(-1)  # (B, C, H, W, 1) -> (B, C, H, W)

    # Squeeze kwargs tensors as well
    for k, v in kwargs.items():
        if torch.is_tensor(v):
            while v.dim() > 5 or (v.dim() == 5 and v.shape[-1] == 1):
                if v.shape[-1] == 1:
                    v = v.squeeze(-1)
                else:
                    break
            kwargs[k] = v

    input_is_5d = kspace_input.dim() == 5
    original_batch_size = kspace_input.shape[0]  # noqa: F841

    # Use RepetitionFusion for 5D data instead of flattening
    D = None  # unbound on the 4-D path in the original; read only when input_is_5d
    if input_is_5d:
        B, C, H, W, D = kspace_input.shape  # TorchIO format: depth is last

        # For volumetric TorchIO data, flatten depth into batch dimension
        # [B, C, H, W, D] -> [B*D, C, H, W]
        kspace_input = kspace_input.permute(0, 4, 1, 2, 3).reshape(B * D, C, H, W)
        if units_sigma is not None and units_sigma.numel() > 1:
            units_sigma = units_sigma.reshape(-1).repeat_interleave(D)

        # Now kspace_input is (B*D, C, H, W)

    # 1. PHYSICS TRANSFORM: k-Space -> Image Space (skipping if force_pure_kspace)
    # Check if input is complex tensor or stacked real
    input_was_complex = torch.is_complex(kspace_input)

    # Guard against single-channel magnitudes:
    # If C=1, zero-pad imaginary channel BEFORE any branching so the
    # `kspace_input.shape[1] == 2` fast-path is taken and no odd-channel
    # validation guard triggers downstream.
    if not torch.is_complex(kspace_input) and kspace_input.shape[1] == 1:
        kspace_input = torch.cat([kspace_input, torch.zeros_like(kspace_input)], dim=1)

    if torch.is_complex(kspace_input):
        kspace_complex = kspace_input
    else:
        # Assumes stacked real/imag (B, 2*N, H, W) -> (B, N, H, W) complex
        # If C=2, B,2,H,W -> B,H,W complex
        if kspace_input.shape[1] == 2:
            kspace_complex = torch.complex(kspace_input[:, 0], kspace_input[:, 1])
        else:
            # Group groups of 2
            # CRITICAL: At this point kspace_input MUST be 4D (B, C, H, W)
            if kspace_input.dim() != 4:
                raise ValueError(
                    f"Expected 4D tensor for view_as_complex, got {kspace_input.dim()}D "
                    f"with shape {kspace_input.shape}. "
                    f"Channels: {kspace_input.shape[1] if kspace_input.dim() >= 2 else 'N/A'}"
                )

            # Validate that we have even number of channels for complex conversion
            if kspace_input.shape[1] % 2 != 0:
                if kspace_input.shape[1] == 1:
                    # Automatically pad single-channel inputs (magnitude/real)
                    # with a zero imaginary channel for complex conversion
                    kspace_input = torch.cat([kspace_input, torch.zeros_like(kspace_input)], dim=1)
                else:
                    # Zero-padding an odd stack invents an imaginary part for the last
                    # real channel and reads the result as complex coils; refuse instead.
                    raise ValueError(
                        f"[FourierBridgeNetwork] odd channel count C={kspace_input.shape[1]} cannot be "
                        "read as real/imag pairs; supply an even real-stacked k-space or a complex tensor."
                    )

            # Additional validation: check that after permute, last dimension is 2
            permuted = kspace_input.permute(0, 2, 3, 1).contiguous()
            if permuted.shape[-1] % 2 != 0:
                raise ValueError(
                    f"After permute, last dimension must be even (for complex pairs). "
                    f"Got shape {permuted.shape}. Original shape: {kspace_input.shape}"
                )

            # Reshape to isolate complex pairs: (B, H, W, C) -> (B, H, W, C//2, 2)
            # This ensures view_as_complex always sees a last dimension of 2
            B_dim, H_dim, W_dim, C_dim = permuted.shape  # noqa: N806
            permuted_reshaped = permuted.view(B_dim, H_dim, W_dim, C_dim // 2, 2)

            kspace_input_view = torch.view_as_complex(permuted_reshaped)  # (B, H, W, C/2)
            kspace_complex = kspace_input_view.permute(0, 3, 1, 2)  # (B, C/2, H, W)
    image_output, image_space_complex, seats = forward_backbone.run_backbone(
        self, timesteps, D, geometry, input_is_5d, kspace_complex, kwargs, units_sigma
    )
    return forward_finish.finish_forward(
        self,
        image_output,
        image_space_complex,
        input_is_5d,
        input_was_complex,
        kspace_complex,
        original_shape,
        seats,
        units_sigma,
    )

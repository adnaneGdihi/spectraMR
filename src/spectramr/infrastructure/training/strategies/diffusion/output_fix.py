"""Output extraction and shape fixing of DiffusionTrainingStrategy."""

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _extract_and_fix_output(
    self,
    predicted_output: Any,
    target_batch: torch.Tensor,
    scale: torch.Tensor | None,
    input_batch: torch.Tensor,
    is_cold_diffusion: bool,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract prediction from model output and apply post-processing.

    Handles:
    - Output extraction from tuple/dict/tensor formats
    - Channel mismatch fixing
    - Scale normalization
    - Data consistency layer application

    Args:
        predicted_output: Raw output from generator model.
        target_batch: Ground truth tensor.
        scale: Normalization scale factor (if applicable).
        input_batch: Original undersampled input tensor for data consistency.
        is_cold_diffusion: Whether using cold diffusion.
        mask: K-space mask for data consistency.

    Returns:
        Tuple of (hr_fakes_for_loss, target_for_loss) ready for loss computation.
    """

    def _complex_to_real_stacked(t: torch.Tensor) -> torch.Tensor:
        """Convert complex tensor to real-stacked [B, 2C, H, W].

        Handles both 4D [B,C,H,W] and 5D [B,C,H,W,D] complex inputs.
        view_as_real appends a dim of size 2, so 4D→5D and 5D→6D.
        We squeeze trailing singleton D dims first, convert, then restore.
        """
        if not torch.is_complex(t):
            return t
        # Squeeze trailing singleton dims from TorchIO (B,C,H,W,1)
        was_5d = False
        D_orig = 1  # noqa: N806
        while t.ndim > 4 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        if t.ndim == 5:
            # Volumetric: [B, C, H, W, D] → flatten depth into batch
            was_5d = True
            B, C, H, W, D_orig = t.shape  # noqa: N806
            t = t.permute(0, 4, 1, 2, 3).reshape(B * D_orig, C, H, W)
        # Now t is 4D complex [B', C, H, W]
        # view_as_real → [B', C, H, W, 2], permute → [B', C, 2, H, W]
        t_real = torch.view_as_real(t).permute(0, 1, 4, 2, 3).contiguous()
        Bp, Cp, Dp, Hp, Wp = t_real.shape  # D is always 2  # noqa: N806
        t_real = t_real.view(Bp, Cp * Dp, Hp, Wp)  # [B', 2C, H, W]
        if was_5d:
            # Restore: [B*D, 2C, H, W] → [B, 2C, H, W, D]
            t_real = t_real.view(B, D_orig, Cp * Dp, Hp, Wp).permute(0, 2, 3, 4, 1)
        return t_real

    # Extract prediction from various output formats
    if isinstance(predicted_output, tuple):
        hr_fakes_for_loss = predicted_output[0]
    elif isinstance(predicted_output, dict):
        if "image" in predicted_output:
            hr_fakes_for_loss = predicted_output["image"]
        elif "kspace" in predicted_output:
            hr_fakes_for_loss = predicted_output["kspace"]
        else:
            hr_fakes_for_loss = next(iter(predicted_output.values()))
    else:
        hr_fakes_for_loss = predicted_output

    # Fix channel mismatches
    # CRITICAL FIX: Compare complex channels with complex channels, or real with real
    fakes_channels = hr_fakes_for_loss.shape[1]
    target_channels = target_batch.shape[1]

    if not torch.is_complex(hr_fakes_for_loss) and torch.is_complex(target_batch):
        # hr_fakes is real [B, 2C, H, W], target is complex [B, C, H, W]
        # We align them to REAL-STACKED domain to enable real-valued losses (like L1, MSE)
        target_batch = _complex_to_real_stacked(target_batch)
        target_channels = target_batch.shape[1]

        if fakes_channels != target_channels:
            logger.warning(
                f"Aligned target batch to Real-Stacked, but channels still mismatch: Fakes={fakes_channels}, Target={target_channels}. Truncating Fakes."
            )
            hr_fakes_for_loss = hr_fakes_for_loss[:, :target_channels]
            fakes_channels = target_channels
    elif torch.is_complex(hr_fakes_for_loss) and not torch.is_complex(target_batch):
        # hr_fakes is complex [B, C, H, W], target is real [B, 2C, H, W]
        # Convert fakes to Real-Stacked domain to match target and enable real-valued losses
        hr_fakes_for_loss = _complex_to_real_stacked(hr_fakes_for_loss)
        fakes_channels = hr_fakes_for_loss.shape[1]

        if fakes_channels != target_channels:
            logger.warning(
                f"Aligned fakes batch to Real-Stacked, but channels still mismatch: Fakes={fakes_channels}, Target={target_channels}. Truncating Fakes."
            )
            hr_fakes_for_loss = hr_fakes_for_loss[:, :target_channels]
            fakes_channels = target_channels
    elif torch.is_complex(hr_fakes_for_loss) and torch.is_complex(target_batch):
        # Both are complex. We convert BOTH to Real-Stacked to avoid complex gradients in PyTorch losses (e.g. L1Loss only supports real scalars)
        target_batch = _complex_to_real_stacked(target_batch)
        target_channels = target_batch.shape[1]

        hr_fakes_for_loss = _complex_to_real_stacked(hr_fakes_for_loss)
        fakes_channels = hr_fakes_for_loss.shape[1]

        if fakes_channels != target_channels:
            logger.warning(
                f"Both complex, converted to Real-Stacked, but channels still mismatch: Fakes={fakes_channels}, Target={target_channels}. Truncating Fakes."
            )
            hr_fakes_for_loss = hr_fakes_for_loss[:, :target_channels]
            fakes_channels = target_channels
    elif not torch.is_complex(hr_fakes_for_loss) and not torch.is_complex(target_batch):
        # Both are naturally real-stacked (or purely magnitude/real).
        # If channels still mismatch significantly, truncate the predictions.
        # This is expected for multi-repetition models where generator outputs
        # out_channels * num_repetitions > target_channels.
        if fakes_channels != target_channels:
            if not getattr(self, "_logged_real_stacked_truncation", False):
                logger.info(
                    f"Real-stacked channel alignment: Fakes={fakes_channels}, Target={target_channels}. "
                    f"Truncating {'target' if fakes_channels < target_channels else 'fakes'} to match."
                )
                self._logged_real_stacked_truncation = True
            else:
                logger.debug(
                    f"Real-stacked channel alignment: Fakes={fakes_channels} vs Target={target_channels}"
                )
            if fakes_channels > target_channels:
                # Model outputs more channels than target (multi-rep) — truncate fakes
                hr_fakes_for_loss = hr_fakes_for_loss[:, :target_channels]
                fakes_channels = target_channels
            else:
                # Model outputs fewer channels than target (cross-contrast out<in)
                # Take LAST channels = target contrast (M4Raw stacks [source|target])
                target_batch = target_batch[:, -fakes_channels:]
                target_channels = fakes_channels

    # Apply scale normalization to BOTH prediction and target
    # Scale is applied per-sample during kspace normalization, so both must be scaled
    # NOTE: target_batch and hr_fakes_for_loss are ALREADY scaled!
    # target_batch was scaled in _prepare_diffusion_inputs -> apply_kspace_normalization
    # hr_fakes_for_loss is the output of the generator, which received scaled inputs
    # Therefore, we DO NOT divide by scale again here to avoid double division.
    target_for_loss = target_batch
    hr_fakes_for_loss_scaled = hr_fakes_for_loss

    if scale is not None:  # noqa: SIM102
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"[Scale Normalization] Scale factor was applied in preprocessing. "
                f"Scale shape: {scale.shape}, Scale min/max: [{scale.min().item():.4f}, {scale.max().item():.4f}]"
            )

    return hr_fakes_for_loss_scaled, target_for_loss

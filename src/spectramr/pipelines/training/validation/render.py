"""Rendering helpers for validation images."""

import logging

import torch

logger = logging.getLogger(__name__)


def _percentile_window(img: "torch.Tensor") -> "torch.Tensor":
    """Per-sample window a batch of images to ``[0, 1]`` for TensorBoard/disk.

    Uses the 0.5th to 99.5th percentile so single-pixel outliers (k-space DC
    spikes, Gibbs ringing) cannot squash the anatomy into a narrow band.

    When that percentile span collapses the window falls back to full
    **min-max** before conceding black. A sparse-but-real image — e.g. a
    validation panel masked to the anatomical object support, where >99.5% of
    the frame is exactly zero — has a degenerate percentile span but is *not*
    constant, and returning zeros for it renders a plausible-looking black PNG
    that hides the signal (CLAUDE.md #9: no silent fallbacks). Only a genuinely
    constant frame, which has no window to stretch, renders black.

    Regression: the 2026-07 ``exp_vf_01_subvoxel_superres_v2`` run logged
    ``target_mag range before norm: [0.0000, 92.7404] -> after: [0.0000,
    0.0000]`` and wrote every validation ``real``/``fake`` PNG as pure black.
    """
    if img.numel() == 0:
        return torch.zeros_like(img, dtype=torch.float32)

    batch = img.shape[0]
    flat = img.reshape(batch, -1).float()
    # One sort, since torch.quantile syncs; a NaN pixel (a failed fit) leaves the window, not the image.
    known = ~torch.isnan(flat)
    ranked = torch.where(known, flat, float("inf")).sort(dim=1).values
    last = (known.sum(dim=1) - 1).clamp_min(0)

    def _percentile(frac: float) -> torch.Tensor:
        pos = frac * last.double()
        lo = pos.long()
        w = pos - lo
        low = ranked.gather(1, lo[:, None])[:, 0]
        high = ranked.gather(1, torch.minimum(lo + 1, last)[:, None])[:, 0]
        return low * (1.0 - w).float() + high * w.float()

    vmin, vmax = _percentile(0.005), _percentile(0.995)
    degenerate = (vmax - vmin) < 1e-8  # percentile span collapsed -> widen to min-max
    vmin = torch.where(degenerate, ranked[:, 0], vmin)
    vmax = torch.where(degenerate, ranked.gather(1, last[:, None])[:, 0], vmax)
    rng = vmax - vmin
    shape = (batch,) + (1,) * (img.dim() - 1)
    windowed = ((img.float() - vmin.view(shape)) / rng.clamp_min(1e-8).view(shape)).clamp(0, 1)
    # a genuinely constant frame has no window: render black
    black = (rng < 1e-8).view(shape) & ~torch.isnan(windowed)
    return torch.where(black, torch.zeros_like(windowed), windowed)


def _slices_to_show(target_mag: torch.Tensor, max_images: int) -> list[int]:
    """Rows of ``[N, C, H, W]`` magnitudes to preview: at most ``max_images``, evenly spaced.

    A volume folded into rows starts and ends in air, so its first rows are blank. Only rows whose
    foreground is at least half that of the fullest row are candidates; the choice reads the target
    alone, so every pass and every arm shows the same slices.
    """
    n = target_mag.shape[0]
    if n <= max_images:
        return list(range(n))
    rows = torch.nan_to_num(target_mag.float()).reshape(n, -1)
    foreground = (rows > 0.1 * rows.max()).sum(dim=1)
    shown = (foreground >= 0.5 * foreground.max()).nonzero()[:, 0].tolist()
    if len(shown) <= max_images:
        return shown
    step = len(shown) / max_images
    return [shown[int((i + 0.5) * step)] for i in range(max_images)]


def _ensure_4d(t: torch.Tensor) -> torch.Tensor:
    """Ensure tensor is 4D BCHW format for TensorBoard logging.

    Handles:
    - 2D: (H, W) → (1, 1, H, W)
    - 3D: (C, H, W) → (1, C, H, W)
    - 4D: (B, C, H, W) → unchanged
    - 5D: (B, C, H, W, D) → (B*D, C, H, W) [flatten batch & depth]
    """
    t = t.float()
    if t.ndim == 2:
        return t.unsqueeze(0).unsqueeze(0)
    if t.ndim == 3:
        return t.unsqueeze(0)
    if t.ndim == 4:
        return t
    if t.ndim >= 5:
        # Handle volumetric data: (B, C, H, W, D) → (B*D, C, H, W)
        shape = list(t.shape)
        b, c = shape[0], shape[1]
        d = shape[-1]
        h, w = shape[-3], shape[-2]
        result = t.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
        logger.debug(f"[_ensure_4d] Converted 5D ({b}, {c}, {h}, {w}, {d}) → 4D {result.shape}")
        return result
    # For any other dimension, try to squeeze/unsqueeze intelligently
    logger.warning(f"[_ensure_4d] Unusual tensor dimension: {t.ndim}, shape: {t.shape}")
    while t.ndim < 4:
        t = t.unsqueeze(0)
    while t.ndim > 4:
        if t.shape[0] == 1:  # noqa: SIM108
            t = t.squeeze(0)
        else:
            t = t.squeeze(-1)
    return t.float()


def _to_magnitude(t: torch.Tensor) -> torch.Tensor:
    """Convert complex-valued tensor to magnitude image.

    For real-valued [B, C, H, W] with even C: treats channels
    as interleaved real/imaginary pairs and computes RSS
    complex magnitude: sqrt(sum(|z_i|^2)).
    """
    if torch.is_complex(t):
        # RSS for multi-coil complex
        if t.shape[1] > 1:
            return torch.sqrt((t.real**2 + t.imag**2).sum(dim=1, keepdim=True) + 1e-8)
        return torch.abs(t)

    # Handle 5D volumetric: [B, C, H, W, D] -> [B, 1, H, W, D]
    if t.ndim >= 5:
        if t.shape[1] > 1:
            return torch.sqrt((t**2).sum(dim=1, keepdim=True) + 1e-8)
        return t

    # Handle 4D: [B, C, H, W] -> [B, 1, H, W]
    if t.ndim == 4:
        if t.shape[1] % 2 == 0 and not t.is_complex():
            # Interleaved real/imaginary → complex magnitude
            B, C, H, W = t.shape
            t_reshaped = t.permute(0, 2, 3, 1).contiguous().float().view(B, H, W, C // 2, 2)
            t_complex = torch.view_as_complex(t_reshaped).permute(0, 3, 1, 2)
            return torch.sqrt(torch.sum(t_complex.abs() ** 2, dim=1, keepdim=True) + 1e-8)
        elif t.shape[1] > 1:
            # RSS combine for multi-channel
            return torch.sqrt((t**2).sum(dim=1, keepdim=True) + 1e-8)
        return t

    # Real-valued tensors with ndim < 4 (the [B, C, L] outputs
    # of 1-D models such as ``cs_mno_operator``) are already
    # magnitude-like; return them rather than fall off the end
    # and hand ``_run_validation`` a None.
    return t


def _kspace_to_image(ksp: torch.Tensor) -> torch.Tensor:
    """Convert k-space to image domain.

    Assumes k-space is in either complex dtype or BCHW split format.
    Handles both 4D and 5D volumetric data.
    Output is always 4D or less (never 5D).
    """
    try:
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        # If 5D, flatten to 4D first to fulfill docstring contract
        if ksp.ndim >= 5:
            shape = list(ksp.shape)
            b, c = shape[0], shape[1]
            d = shape[-1]
            h, w = shape[-3], shape[-2]
            ksp = ksp.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)

        if torch.is_complex(ksp):
            img = ifft2c(ksp)
            return img

        # Handle 4D volumetric k-space [B*D, C, H, W] after flattening (or native 4D)
        if ksp.ndim == 4:
            if ksp.shape[1] % 2 == 0:
                b, c, h, w = ksp.shape
                ksp_reshaped = (
                    ksp.permute(0, 2, 3, 1)
                    .contiguous()
                    .float()  # view_as_complex requires float32
                    .view(b, h, w, c // 2, 2)
                )
                ksp_complex = torch.view_as_complex(ksp_reshaped).permute(0, 3, 1, 2)
                img = ifft2c(ksp_complex)
                img = img.unsqueeze(1) if img.ndim == 3 else img
                return img
            if ksp.shape[1] == 1:
                # Single real channel claimed to be k-space → treat as
                # the real part with imaginary = 0 and IFFT. This is
                # the right interpretation for magnitude-real-only
                # k-space outputs (rare but valid); falling through would
                # render the raw CNN output as image-domain (the
                # ``unrolled_reconstruction`` "DC blob" PNG signature).
                ksp_complex = torch.complex(ksp.float(), torch.zeros_like(ksp).float())
                img = ifft2c(ksp_complex)
                return img

        raise ValueError(
            "[ImageLogging] _kspace_to_image was asked to IFFT a "
            f"tensor with shape={tuple(ksp.shape)} dtype={ksp.dtype} "
            "that is neither complex, even-channel real-stacked "
            "[R0,I0,...], nor single-channel real. Refusing to "
            "silently fall through (CLAUDE.md #9): the rendered "
            "PNG would otherwise be misinterpreted k-space."
        )
    except ValueError:
        # Loud-fail: the visualization layer must not lie about domain.
        # Strategy/YAML must be fixed (not the visualization fallback).
        raise
    except Exception as e:
        logger.warning(
            f"[ImageLogging] _kspace_to_image IFFT failed: {e}, "
            f"input shape={ksp.shape}, dtype={ksp.dtype}, "
            f"device={ksp.device}. Falling back to raw tensor "
            f"(magnitude will be applied downstream)."
        )
        return ksp

"""Bridge-loss body of CrossContrastKspaceDiffusionStrategy, moved out of the class file."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.fft_ops import ifft2c

from .mixins.utils import _callable_accepts_kwarg


def bridge_losses(
    self: Any,
    gen: Any,
    batch: Any,
    k_src: torch.Tensor,
    k_dst: torch.Tensor,
    kwargs: dict[str, Any],
    *,
    image_domain: bool,
) -> dict[str, torch.Tensor]:
    B = k_src.shape[0]
    t = torch.rand(B, device=k_src.device)
    contrast_idx = read_batch_field(batch, "contrast_idx")
    k_t = self.forward_corrupt(k_src, k_dst, t)

    # The bridge interpolant is what the model sees, and it is formed here --
    # ``first_steps/input_prepared`` is captured before the forward pass and
    # holds neither endpoint. Declare the real one; the wrapper emits it
    # under ``diffusion_step`` (non-negotiable 14).
    dom = "image" if image_domain else "kspace"
    declared = {f"{dom}_interpolant": k_t, f"{dom}_source": k_src, f"{dom}_target": k_dst}
    self._declare_model_input(
        declared,
        # Named explicitly rather than left to the config union: the k-space path
        # raises unless the batch supplies paired k-space, and the image path holds
        # RSS magnitudes, whatever ``data.dataset_type`` happens to say.
        in_kspace_keys=set() if image_domain else set(declared),
        extra={
            "model_input_key": f"{dom}_interpolant",
            "note": (
                "Cross-contrast feeds forward_corrupt(k_src, k_dst, t) -- the "
                "bridge interpolant between the source and destination "
                "contrasts, formed inside this step. Seeing it beside both "
                "endpoints is what shows the bridge fired rather than the "
                "arm collapsing to a plain denoiser (audit A5)."
            ),
        },
    )

    # Introspection, not try/except (SAQ-001): `except TypeError` cannot tell
    # "this generator has no contrast_idx kwarg" from "the forward raised a
    # TypeError three frames down". The second is a real bug, and swallowing
    # it silently retrains the arm as an unconditioned denoiser -- the same
    # facade shape the k-space guard above raises on. `_callable_accepts_kwarg`
    # honours `**kwargs` and caches per underlying function.
    #
    # `getattr(gen, "forward", gen)` matches `_generator_accepts_time`: an
    # nn.Module must be introspected through `.forward` (its `__call__` is
    # `(*args, **kwargs)`, so VAR_KEYWORD would answer True for everything),
    # while a plain callable's own signature IS its forward signature.
    if _callable_accepts_kwarg(getattr(unwrap_model(gen), "forward", gen), "contrast_idx"):
        dst_hat = gen(k_t, t, contrast_idx=contrast_idx)
    else:
        dst_hat = gen(k_t, t)

    if torch.is_complex(dst_hat):
        destination = (dst_hat - k_dst).abs().pow(2).mean()
    else:
        destination = F.mse_loss(dst_hat, k_dst.real if torch.is_complex(k_dst) else k_dst)
    destination = self.lambda_destination * destination

    # Residual fidelity: corruption-removed k-space should match k_src*(1-a).
    a = self.alpha_schedule(t).view(-1, *([1] * (k_t.dim() - 1)))
    residual_target = (1 - a) * k_src
    residual_pred = k_t - a * dst_hat
    if torch.is_complex(residual_pred):
        residual = (residual_pred - residual_target).abs().pow(2).mean()
    else:
        residual = F.mse_loss(
            residual_pred,
            (residual_target.real if torch.is_complex(residual_target) else residual_target),
        )
    residual = self.lambda_residual * residual

    out: dict[str, torch.Tensor] = {
        "loss_destination": destination,
        "loss_residual": residual,
        "loss_total": destination + residual,
    }
    # Image-domain endpoint: the destination image is ifft2c of the destination k-space, and the
    # prediction is ifft2c of the predicted k-space. Magnitudes match the arm's rss_image output.
    if image_domain:
        aux = self._apply_builder_image_losses(dst_hat, k_dst, out)
    else:
        aux = self._apply_builder_image_losses(ifft2c(dst_hat).abs(), ifft2c(k_dst).abs(), out)
    if aux is not None:
        out["loss_total"] = out["loss_total"] + aux
    # Per-contrast diagnostic breakdown is GPU-sync heavy (.tolist(), .any(),
    # .sum()) so we only emit it at log-interval steps to keep the hot path
    # sync-free. CLAUDE.md "Training-loop performance rules" forbid these
    # syncs in the inner loop.
    log_interval = getattr(self, "_cached_log_interval", None) or 100
    current_step = int(kwargs.get("iteration", 0))
    if contrast_idx is not None and current_step % log_interval == 0:
        # Detach once — diagnostics never need gradient.
        sq_err = (dst_hat - k_dst).abs().pow(2).detach()
        # Mean over non-batch dims so we have a scalar per sample.
        per_sample = sq_err.flatten(1).mean(dim=1) if sq_err.dim() > 1 else sq_err
        for c in contrast_idx.unique().tolist():
            mask = contrast_idx == c
            count = mask.sum().clamp(min=1)
            out[f"loss_contrast_{int(c)}"] = (per_sample * mask.float()).sum() / count
    return out

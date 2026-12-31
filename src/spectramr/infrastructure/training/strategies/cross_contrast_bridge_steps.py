"""Bridge step of CrossContrastKspaceDiffusionStrategy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepContext
from .engine.terms import Term, shared_parts
from .listed_loss_build import pair_term
from .mixins.utils import _callable_accepts_kwarg


def bridge_inputs(
    self: Any,
    gen: Any,
    batch: Any,
    k_src: torch.Tensor,
    k_dst: torch.Tensor,
    *,
    image_domain: bool,
) -> PreparedInputs:
    """Corrupt along the source->destination bridge at one time per sample."""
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

    return PreparedInputs(
        k_t,
        batch_context={
            "gen": gen,
            "t": t,
            "contrast_idx": contrast_idx,
            "alpha": self.alpha_schedule(t).view(-1, *([1] * (k_t.dim() - 1))),
            "k_src": k_src,
            "target": k_dst,
            "image_domain": image_domain,
        },
    )


def bridge_prediction(prepared: PreparedInputs) -> Prediction:
    ctx = prepared.batch_context
    gen, k_t, t = ctx["gen"], prepared.model_input, ctx["t"]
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
        return Prediction(gen(k_t, t, contrast_idx=ctx["contrast_idx"]))
    return Prediction(gen(k_t, t))


def _destination(prepared: PreparedInputs, dst_hat: torch.Tensor) -> torch.Tensor:
    """The destination in the prediction's number type."""
    k_dst = prepared.batch_context["target"]
    if torch.is_complex(k_dst) and not torch.is_complex(dst_hat):
        return k_dst.real
    return k_dst


def bridge_pair(prepared: PreparedInputs, prediction: Prediction) -> LossInputs:
    """The image-domain pair the declared image losses grade."""
    dst_hat = prediction.output
    k_dst = _destination(prepared, dst_hat)
    # Image-domain endpoint: the destination image is ifft2c of the destination k-space, and the
    # prediction is ifft2c of the predicted k-space. Magnitudes match the arm's rss_image output.
    if prepared.batch_context["image_domain"]:
        return LossInputs(pred=dst_hat, target=k_dst)
    return LossInputs(pred=ifft2c(dst_hat).abs(), target=ifft2c(k_dst).abs())


def bridge_terms(self: Any, step: TrainingStepInput) -> tuple[LossTerm, ...]:
    """Destination and residual fidelity, plus a per-contrast breakdown at log steps."""

    def destination(ctx: StepContext) -> tuple[torch.Tensor, ...]:
        dst_hat = ctx.prediction.output
        return dst_hat, _destination(ctx.prepared, dst_hat)

    def residual(ctx: StepContext) -> tuple[torch.Tensor, ...]:
        # Residual fidelity: corruption-removed k-space should match k_src*(1-a).
        dst_hat = ctx.prediction.output
        a = ctx.prepared.batch_context["alpha"]
        residual_target = (1 - a) * ctx.prepared.batch_context["k_src"]
        residual_pred = ctx.prepared.model_input - a * dst_hat
        if torch.is_complex(residual_target) and not torch.is_complex(residual_pred):
            residual_target = residual_target.real
        return residual_pred, residual_target

    terms: list[LossTerm] = [
        pair_term(self, "loss_destination", "bridge_destination", destination),
        *self._live(pair_term(self, "loss_residual", "bridge_residual", residual)),
    ]
    # Per-contrast diagnostic breakdown is GPU-sync heavy (.tolist(), .any(),
    # .sum()) so we only emit it at log-interval steps to keep the hot path
    # sync-free. CLAUDE.md "Training-loop performance rules" forbid these
    # syncs in the inner loop.
    batch = self._resolve_legacy_batch(step.input_batch, step.extras)
    contrast_idx = read_batch_field(batch, "contrast_idx")
    log_interval = getattr(self, "_cached_log_interval", None) or 100
    current_step = int(step.extras.get("iteration", 0))
    if contrast_idx is None or current_step % log_interval:
        return tuple(terms)

    present = contrast_idx.unique().tolist()

    def breakdown(ctx: StepContext) -> Mapping[str, torch.Tensor]:
        dst_hat = ctx.prediction.output
        # Detach once — diagnostics never need gradient.
        sq_err = (dst_hat - _destination(ctx.prepared, dst_hat)).abs().pow(2).detach()
        # Mean over non-batch dims so we have a scalar per sample.
        per_sample = sq_err.flatten(1).mean(dim=1) if sq_err.dim() > 1 else sq_err
        out = {}
        for c in present:
            mask = contrast_idx == c
            count = mask.sum().clamp(min=1)
            out[f"loss_contrast_{int(c)}"] = (per_sample * mask.float()).sum() / count
        return out

    column = shared_parts(breakdown)
    terms += [Term(f"loss_contrast_{int(c)}", column(f"loss_contrast_{int(c)}"), None) for c in present]
    return tuple(terms)

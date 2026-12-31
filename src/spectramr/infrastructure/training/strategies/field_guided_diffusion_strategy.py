"""Continuous-field guided diffusion (MICCAI MRIxFields2026, B-3.5).

Source-conditioned Gaussian diffusion that generates the target-field image, with
**classifier-free guidance on the continuous field** (field-CFG). The score net
``ε_θ(x_t, t, b | src)`` (:class:`FieldGuidedScoreUNet`) is conditioned on the source
image ``src`` (always-on translation condition) and the continuous target field ``b``
(``= 10**(log10 B0)``). During training the field is dropped with probability
``guidance_prob`` (the net's learned null-field FiLM takes over); at sampling the
field-conditional and null-field scores are combined,
``eps = eps_null + guidance_scale*(eps_field - eps_null)``. ``guidance_scale = 1`` recovers plain
conditional sampling (no guidance), so the knob directly tests field-CFG against it.

Self-contained on the standard DDPM math (cosine/linear ``alphas_cumprod`` + DDIM
deterministic reverse), reusing the registered ``FieldGuidedScoreUNet`` rather than the
shared k-space diffusion machinery. Pure helpers hold the testable math.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.sampler_sweep import SweepFacts, swept_guidance, swept_steps
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .eps_matching import make_alphas_cumprod, noised
from .listed_loss_build import pair_term
from .reconstruction import ReconstructionTrainingStrategy


@torch.no_grad()
def field_guided_sample(
    model: Any,
    src: torch.Tensor,
    b_t: torch.Tensor,
    *,
    alphas_cumprod: torch.Tensor,
    n_steps: int = 50,
    guidance_scale: float = 3.0,
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """DDIM (deterministic) reverse sampling with field-CFG, from noise → target.

    At each step the field-conditional score is computed; when ``guidance_scale != 1``
    the null-field score is also computed and the guided score
    ``eps_null + guidance_scale*(eps_field - eps_null)`` is used. The source image conditions every
    step (translation); the field is the guided variable. ``guidance_scale = 1`` is
    plain conditional sampling.
    """
    timesteps = alphas_cumprod.shape[0]
    n = max(1, min(int(n_steps), timesteps))
    idx = torch.linspace(timesteps - 1, 0, n, device=src.device).round().long().tolist()
    bsz = src.shape[0]
    ones = torch.ones(bsz, device=src.device)
    zeros = torch.zeros(bsz, device=src.device)
    x = torch.randn_like(src)
    for i in range(n):
        t = idx[i]
        t_batch = torch.full((bsz,), t, device=src.device, dtype=torch.long)
        eps = model(
            x,
            timesteps=t_batch,
            field_strength=b_t,
            cond_image=src,
            field_cond=ones,
            contrast_id=contrast_id,
        )
        if guidance_scale != 1.0:
            eps_u = model(
                x,
                timesteps=t_batch,
                field_strength=b_t,
                cond_image=src,
                field_cond=zeros,
                contrast_id=contrast_id,
            )
            eps = eps_u + guidance_scale * (eps - eps_u)
        a_t = alphas_cumprod[t]
        # Data-range guard: CFG extrapolates, and x0_hat feeds the next DDIM update, so the
        # error compounds (unclamped, b35_field_cfg reached PSNR -20.8 dB, negative SSIM).
        # Images are [0,1]; the loose [-1,2] bound only kills divergence, as in the siblings.
        x0_hat = ((x - (1.0 - a_t).sqrt() * eps) / a_t.sqrt().clamp_min(1e-6)).clamp(-1.0, 2.0)
        if i < n - 1:
            a_next = alphas_cumprod[idx[i + 1]]
            x = a_next.sqrt() * x0_hat + (1.0 - a_next).sqrt() * eps
        else:
            x = x0_hat
    # The metrics need [0,1]; the per-step clamp alone gave b35_field_cfg PSNR -3.22 dB.
    return x.clamp(0.0, 1.0)


class FieldGuidedDiffusionStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a source-conditioned, continuous-field-guided diffusion model (B-3.5)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_guided_diffusion", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): the eps-matching term is computed inline; declared
    #: ``losses.image_losses`` are folded onto the x0 estimate the sampler also uses (against the target).
    required_losses: ClassVar[Mapping[str, str]] = {
        "eps_matching": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"eps_matching"})
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "field_guided_diffusion", None)
        self._fgd_timesteps = int(getattr(cfg, "timesteps", 1000)) if cfg else 1000
        self._fgd_schedule = str(getattr(cfg, "beta_schedule", "cosine")) if cfg else "cosine"
        self._fgd_guidance_prob = float(getattr(cfg, "guidance_prob", 0.1)) if cfg else 0.1
        self._fgd_guidance_scale = float(getattr(cfg, "guidance_scale", 3.0)) if cfg else 3.0
        self._fgd_sampling_steps = int(getattr(cfg, "sampling_steps", 50)) if cfg else 50
        self._acp_cache: dict[tuple, torch.Tensor] = {}

    def sampler_sweep_facts(self) -> SweepFacts:
        """Both sweep axes reach the DDIM field-CFG sampler; the validation forward pins its draws."""
        trained = self._fgd_guidance_prob > 0.0
        return SweepFacts("field_guided_ddim", True, True, trained, self._fgd_timesteps)

    def _alphas_cumprod(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (self._fgd_timesteps, self._fgd_schedule, str(device), str(dtype))
        acp = self._acp_cache.get(key)
        if acp is None:
            acp = make_alphas_cumprod(
                self._fgd_timesteps, self._fgd_schedule, device=device, dtype=dtype
            )
            self._acp_cache[key] = acp
        return acp

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (
            pair_term(
                self,
                "loss_eps",
                "eps_matching",
                lambda ctx: (ctx.prediction.output, ctx.prepared.batch_context["noise"]),
            ),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The noised target, with per-sample field dropout (the CFG training rule)."""
        batch = mapping_batch(self, step)
        x0 = batch["target"]
        src = batch["input"]
        b_t = batch["field_strength_target"]
        acp = self._alphas_cumprod(x0.device, x0.dtype)
        bsz = x0.shape[0]
        x_t, t, noise = noised(x0, acp)
        # Field dropout: keep the field with prob (1 - guidance_prob); else use the null.
        keep = torch.rand(bsz, device=x0.device) >= self._fgd_guidance_prob
        return PreparedInputs(
            model_input=x_t,
            forward_kwargs={
                "timesteps": t,
                "field_strength": b_t,
                "cond_image": src,
                "field_cond": keep.float(),
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": x0, "noise": noise, "a_t": acp[t].reshape(-1, 1, 1, 1)},
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        """Declared image losses grade the x0 estimate (and clamp) of the sampler's update."""
        a_t, eps = prepared.batch_context["a_t"], prediction.output
        x0_hat = (prepared.model_input - (1.0 - a_t).sqrt() * eps) / a_t.sqrt().clamp_min(1e-6)
        return LossInputs(pred=x0_hat.clamp(-1.0, 2.0), target=prepared.batch_context["target"])

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample target field + contrast id into batch_context (the gated
        seam only forwards fields the signature declares)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = field-CFG sampling from the source to the target field."""
        src = batch_context.get("input", input_batch)
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "FieldGuidedDiffusionStrategy validation requires per-sample "
                "'field_strength_target' (set data.expose_field_strength_target on the "
                "mrixfields dataset). Got field_strength_target=None."
            )
        acp = self._alphas_cumprod(src.device, src.dtype)
        gen = self.env.generator
        n_steps = swept_steps(self) or getattr(self, "_fgd_sampling_steps", 50)
        gscale = swept_guidance(self) or getattr(self, "_fgd_guidance_scale", 3.0)
        # The reverse loop (2 forwards per step under CFG) over a full val batch can OOM;
        # validation.loader.chunk_size samples it in micro-batches.
        val_cfg = getattr(self.config, "validation", None)
        chunk = int((val_cfg.loader.chunk_size if val_cfg else 0) or 0)
        b_t = b_t if torch.is_tensor(b_t) else torch.as_tensor(b_t, device=src.device)
        cid = batch_context.get("contrast_id", kwargs.get("contrast_id"))
        if chunk > 0 and src.shape[0] > chunk:
            outs = [
                field_guided_sample(
                    gen,
                    src[i : i + chunk],
                    b_t[i : i + chunk],
                    alphas_cumprod=acp,
                    n_steps=n_steps,
                    guidance_scale=gscale,
                    contrast_id=None if cid is None else cid[i : i + chunk],
                )
                for i in range(0, src.shape[0], chunk)
            ]
            return torch.cat(outs, dim=0)
        return field_guided_sample(
            gen,
            src,
            b_t,
            alphas_cumprod=acp,
            n_steps=n_steps,
            guidance_scale=gscale,
            contrast_id=cid,
        )

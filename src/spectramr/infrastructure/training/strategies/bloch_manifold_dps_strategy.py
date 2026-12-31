r"""Bloch-Manifold-Constrained DPS training strategy (Idea 2 / B-2).

Per Phase-0.5 F6 of ``TODO/VF_CAMPAIGN_IMPLEMENTATION_PLAN.md`` this
strategy is ``(BaseTrainingStrategy, KspaceMixin)`` and **composes** the
diffusion sampler / score-net as *models* — it does **not** inherit the
model-side ``DiffusionMixin`` / ``PhysicsMixin``.

The training half is the *standard* DDPM ε-prediction objective on clean
images (Ho et al. 2020): sample ``t``, form
:math:`x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\varepsilon`,
and minimise :math:`\lVert\hat\varepsilon_\phi(x_t,t)-\varepsilon\rVert^2`.
This mirrors the existing ``diffusion`` strategy's training pipeline; the
**novelty lives entirely in inference**, where
:class:`~spectramr.models.diffusion.bloch_manifold_dps_sampler.BlochManifoldDPSSampler`
interleaves a DPS measurement-likelihood gradient with the per-voxel
Bloch-manifold projection.

The score network is the configured generator. The sampler and projector
are composed lazily (so config-validation construction stays cheap).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term, graded_loss
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.utils import timestep_kwarg_for
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.diffusion.bloch_manifold_dps_sampler import (
    check_reverse_stride,
    rescaled_linear_betas,
)

logger = logging.getLogger(__name__)

_EPS = 1e-8


def _cfg_get(block: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a config sub-block that may be a Pydantic model or dict.

    Until the ``training_mode`` discriminated-union dispatch mounts
    :class:`BlochManifoldDPSConfig` (lead-side wiring), the
    ``training.bloch_manifold_dps`` block arrives as a raw dict via the base
    schema's ``extra='allow'``. Once mounted it is a typed model. This
    helper reads either form so the strategy works in both states.
    """
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


class BlochManifoldDPSStrategy(InlineObjectiveMixin, BaseTrainingStrategy, KspaceMixin):

    validation_skips_input_preparation = (
        "validation noises the target maps for one epsilon-prediction step; the loaded input is unused"
    )
    # #183: the training step never scores train_* metrics; declare none.

    capabilities = StrategyCapabilities(paradigm="bloch_manifold_dps")
    inference_requires: ClassVar[str | None] = (
        "Its generator is a score network that needs a noise level; validation is a "
        "denoising probe, not a reconstruction."
    )
    reports_train_metrics = False

    # parallel_compat: Runs the score network only through its wrapped forward and builds no parameters.
    parallel_compat = frozenset({"replicated"})

    #: The objective is the epsilon-prediction MSE, weighted by its ``mse`` entry; the pair is
    #: (noise estimate, noise), so no image loss is folded on top.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l2"})
    folds_image_losses: ClassVar[bool | None] = False

    r"""DDPM training + Bloch-manifold-constrained DPS sampling.

    Training is standard ε-prediction; only the sampling/validation path
    is novel. Composes the score network (the generator) with a
    :class:`BlochManifoldDPSSampler` at inference.
    """

    @classmethod
    def held_out_level_blocker(cls, config: object, kind: HeldOutLevelKind) -> str | None:
        return (
            f"{cls.__name__} validates one denoise of the clean target and keeps the measurement "
            f"model in its inference-time sampler, so it has no held-out {kind} operator"
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        bm = getattr(self.config.training, "bloch_manifold_dps", None)
        if bm is None:
            raise ValueError(
                "BlochManifoldDPSStrategy requires a training.bloch_manifold_dps "
                "block. Use the diffusion strategy if you do not want the "
                "manifold-projection guidance (no silent fallback, CLAUDE.md #9)."
            )
        self._bm_cfg = bm
        self._sampling_steps = int(_cfg_get(bm, "sampling_steps", 1000))

        # Diffusion timesteps: reuse training.diffusion if present.
        diff = getattr(self.config.training, "diffusion", None)
        diff_ts = (
            _cfg_get(diff, "timesteps", self._sampling_steps)
            if diff is not None
            else self._sampling_steps
        )
        self.num_timesteps = int(diff_ts)
        check_reverse_stride(self._sampling_steps, self.num_timesteps)
        betas = rescaled_linear_betas(self.num_timesteps, self.device)
        self.register_diffusion_buffers(betas)

        self.prediction_type = str(_cfg_get(bm, "prediction_type", "epsilon"))
        if declared_loss_weights(self.config).get("l2") is None:
            raise ValueError(
                "BlochManifoldDPSStrategy trains an epsilon-prediction MSE whose weight lives "
                "on losses.image_losses: declare `- {name: l2, weight: <w>}`."
            )
        self._sampler = None  # lazy — built on first validation/sample call
        # Diffusion strategies own their validation-image logging.
        self.logs_validation_images_in_step = True
        if self.logging_service is not None:
            self.logging_service.log_info(
                "BlochManifoldDPSStrategy initialised: pulse_sequence={}, "
                "sampler={}, zeta={:.3f}, proj_inner={}, T={}.".format(
                    _cfg_get(bm, "pulse_sequence", "spgr"),
                    _cfg_get(bm, "sampler_type", "ddim"),
                    float(_cfg_get(bm, "likelihood_weight_zeta", 1.0)),
                    int(_cfg_get(bm, "projection_inner_iterations", 10)),
                    self.num_timesteps,
                )
            )

    # ------------------------------------------------------------------ #
    # Diffusion buffers
    # ------------------------------------------------------------------ #
    def register_diffusion_buffers(self, betas: torch.Tensor) -> None:
        """Precompute and store the ε-prediction schedule constants."""
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt((1.0 - alphas_cumprod).clamp_min(0.0))

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        r"""Forward diffusion: :math:`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon`."""
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, *([1] * (x0.ndim - 1)))
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, *([1] * (x0.ndim - 1)))
        return sqrt_ab * x0 + sqrt_1mab * noise

    # ------------------------------------------------------------------ #
    # Standard DDPM training step (the non-novel half)
    # ------------------------------------------------------------------ #
    def _to_real_input(self, x: torch.Tensor) -> torch.Tensor:
        """Coerce a (possibly complex / 5D) batch to real model input.

        Complex tensors are stacked to interleaved real/imag channels; a
        trailing singleton depth (TorchIO 5D) is squeezed.

        This DDPM denoises clean *images* (``x0``). If an arm delivers k-space
        (svd coil-processing on ``dataset_type: kspace``) the target is IFFT'd to
        image domain once here, so ``x0`` / the cached REAL reference is a brain
        rather than a centre-bright k-space blob. The decision is the SSOT
        ``needs_ifft_for_visualization`` (see base), so it is a **no-op** for
        ``rss_image`` arms like exp_p2 whose dataset already emits a magnitude
        image — those need no ``target_channels`` change. A k-space-delivering
        Bloch arm must keep the complex pair (``data.target_channels: 2``).
        """
        if x.ndim == 5 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        x = self._ensure_image_domain_target(x)
        if torch.is_complex(x):
            x = torch.view_as_real(x).permute(0, 1, 4, 2, 3).contiguous()
            x = x.reshape(x.shape[0], -1, x.shape[-2], x.shape[-1])
        return x.to(torch.float32)

    @staticmethod
    def _forward_score(model: Any, x_t: torch.Tensor, t: torch.Tensor) -> Any:
        """Run the score network, passing the timestep under the name it binds.

        Dispatch on introspection, never on ``except TypeError`` (SAQ-001). The
        exception cannot distinguish "this backbone has no ``timesteps`` kwarg"
        from "the forward raised a TypeError several frames down"; retrying the
        second as ``model(x_t)`` hid the traceback *and* trained the score
        network unconditioned on t, which still converges to something and so
        never announced itself. ``timestep_kwarg_for`` binds a named ``t`` before
        a ``**kwargs`` catch-all (#2086) and caches per underlying function, so
        this costs one signature lookup per model, not one per step.
        """
        time_kwarg = timestep_kwarg_for(getattr(unwrap_model(model), "forward", model))
        if time_kwarg is not None:
            return model(x_t, **{time_kwarg: t})
        return model(x_t)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("diffusion_mse", graded_loss("l2"), "l2"),)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        r"""Noise the clean image :math:`x_0` at a random timestep; grade the noise (or ``x0``)."""
        x0 = self._to_real_input(step.target_batch)
        b = x0.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        self._declare_model_input({"x_t": x_t, "t": t}, extra={"model_input_key": "x_t"})
        target = noise if self.prediction_type == "epsilon" else x0
        return PreparedInputs(x_t, batch_context={"t": t, "target": target})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        pred = self._forward_score(
            self.generator_model, prepared.model_input, prepared.batch_context["t"]
        )
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        if isinstance(pred, dict):
            pred = pred.get("image", pred.get("sample", next(iter(pred.values()))))
        return Prediction(pred)

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        pred, target = prediction.output, prepared.batch_context["target"]
        if pred.shape != target.shape:
            raise ValueError(
                f"BlochManifoldDPS: score output {tuple(pred.shape)} != target "
                f"{tuple(target.shape)}; set the model's out_channels to the image channels."
            )
        return LossInputs(pred=pred, target=target)

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, float]:
        r"""Smoke-grade validation via a single ε-prediction denoise step.

        The inherited base ``validation_step`` calls the score network as
        ``model(x)`` without ``timesteps``, raising
        ``...forward() missing 1 required positional argument: 'timesteps'`` so
        every validation batch failed (exp_p2, dispatch 20260603_200125 task
        20). Full constrained DPS sampling (``reconstruct``) is the faithful
        inference path but runs ~``sampling_steps`` projected iterations per
        batch — far too slow for the per-iteration validation loop. Instead we
        estimate :math:`\hat x_0` from a single ε-prediction at a fixed
        mid-timestep (the exact forward the training objective uses, so it
        tracks training progress) and score it with the SSOT metrics computer,
        so early stopping can resolve the ``val_*`` monitor.
        """
        x0 = self._to_real_input(target_batch.to(self.device))
        b = x0.shape[0]
        # Deterministic mid-timestep — keeps the val metric comparable run-to-run.
        t = torch.full((b,), self.num_timesteps // 2, device=x0.device, dtype=torch.long)
        # Pinned per batch: an unseeded draw moved the metric between passes of one batch.
        with fixed_validation_draws(x0.device, kwargs.get("batch_idx", 0)):
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        pred = self._forward_score(self.generator_model, x_t, t)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        if isinstance(pred, dict):
            pred = pred.get("image", pred.get("sample", next(iter(pred.values()))))

        if pred.shape != x0.shape:
            raise ValueError(
                f"BlochManifoldDPS: score output {tuple(pred.shape)} != image "
                f"{tuple(x0.shape)}; set the model's out_channels to the image channels."
            )

        if self.prediction_type == "epsilon":
            shape = (-1, *([1] * (x0.ndim - 1)))
            sqrt_ab = self.sqrt_alphas_cumprod[t].view(*shape)
            sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].view(*shape)
            x0_hat = (x_t - sqrt_1mab * pred) / sqrt_ab.clamp_min(1e-8)
        else:  # "sample"/"x0" prediction — the network already emits x̂₀
            x0_hat = pred

        # Exercise the Bloch-manifold projection in validation so the primary
        # metric reflects the CONSTRAINED sampler (this arm's whole novelty).
        # Full constrained DPS sampling is too slow per-iteration, but a SINGLE
        # projection of the Tweedie estimate x̂₀ is cheap and isolates the
        # constraint's effect. Gated on the arm's projection schedule, so the
        # unconstrained baseline (``projection_every`` ≫ ``sampling_steps``) is
        # graded on the raw estimate — keeping the constrained-vs-unconstrained
        # comparison real. (exp_p2 pitfall #16: the projection was never called
        # from validation, so the arm and its baseline scored identically.)
        proj_every = int(_cfg_get(self._bm_cfg, "projection_every", 1))
        projection_active = proj_every <= self._sampling_steps
        sampler = self.build_sampler()
        with torch.no_grad():
            x0_eval = sampler.project(x0_hat) if projection_active else x0_hat
            residual = float(sampler.manifold_residual(x0_eval))

        computer = self._get_validation_metrics_computer(self.config)
        computed = computer.compute(x0_eval, x0)
        result = {f"val_{k}": float(v) for k, v in computed.items()}
        # Low for the constrained arm (projected onto the manifold), higher for
        # the unconstrained baseline — the headline ``bloch_manifold_residual``.
        result["val_bloch_manifold_residual"] = residual
        return result

    # ------------------------------------------------------------------ #
    # Sampler composition (the novel half)
    # ------------------------------------------------------------------ #
    def build_sampler(self):
        """Build (and cache) the Bloch-manifold-constrained DPS sampler."""
        if self._sampler is None:
            from spectramr.models.diffusion.bloch_manifold_dps_sampler import (
                BlochManifoldDPSSampler,
            )

            bm = self._bm_cfg
            param_bounds = {
                "T1": tuple(_cfg_get(bm, "param_bounds_T1_ms", (100.0, 5000.0))),
                "T2": tuple(_cfg_get(bm, "param_bounds_T2_ms", (10.0, 2000.0))),
                "M0": tuple(_cfg_get(bm, "param_bounds_M0", (0.0, 2.0))),
            }
            self._sampler = BlochManifoldDPSSampler(
                score_network=self.generator_model,
                sampling_steps=self._sampling_steps,
                num_timesteps=self.num_timesteps,
                sampler_type=str(_cfg_get(bm, "sampler_type", "ddim")),
                likelihood_weight_zeta=float(_cfg_get(bm, "likelihood_weight_zeta", 1.0)),
                prediction_type=str(_cfg_get(bm, "prediction_type", "epsilon")),
                projection_every=int(_cfg_get(bm, "projection_every", 1)),
                projector_kwargs={
                    "pulse_sequence": str(_cfg_get(bm, "pulse_sequence", "spgr")),
                    "param_bounds": param_bounds,
                    "num_inner_iterations": int(_cfg_get(bm, "projection_inner_iterations", 10)),
                    "gn_damping": float(_cfg_get(bm, "projection_gn_damping", 1e-4)),
                },
            ).to(self.device)
        return self._sampler

    @torch.no_grad()
    def reconstruct(
        self,
        measured_kspace: torch.Tensor,
        coil_sensitivities: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        num_steps: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Run constrained DPS reconstruction from acquired k-space."""
        sampler = self.build_sampler()
        return sampler.sample(
            measured_kspace,
            coil_sensitivities=coil_sensitivities,
            mask=mask,
            num_steps=num_steps,
        )


__all__ = ["BlochManifoldDPSStrategy"]

"""VF-anchored consistency distillation (PR-5 / idea N-B).

Distil a (probability-flow) diffusion teacher into a 1--4-step *consistency*
student :math:`f_\\theta`, enforcing the consistency self-condition with an EMA
teacher PLUS a **noise-gated virtual-fiducial (VF) anchor** that gives a
target-leak-free fidelity certificate.

Consistency model
------------------
A consistency student :math:`f_\\theta` maps any point on the probability-flow
trajectory back to its origin. We enforce

.. math::

    f_\\theta(x_{t_{n+1}}, t_{n+1}) \\approx f_{\\theta^-}(\\hat{x}_{t_n}, t_n)

where :math:`\\theta^-` is an exponential-moving-average (EMA) of
:math:`\\theta` (the *teacher*), and :math:`\\hat{x}_{t_n}` is one
deterministic solver step (Euler on the PF-ODE, here a single denoising step)
from :math:`x_{t_{n+1}}` toward :math:`t_n`. This is the
Song-et-al-2023 consistency-distillation objective.

The EMA teacher is maintained **inside the strategy** as a frozen
``deepcopy`` of the student, updated each step by
``theta^- <- decay * theta^- + (1 - decay) * theta`` (see
:meth:`_update_ema`).

Virtual-fiducial anchor
-----------------------
We compute a **data-independent** marker :math:`m^*` from
:class:`spectramr.infrastructure.physics.virtual_fiducial.VirtualFiducial`
(a fixed Gaussian-grid probe, no dependence on the batch). It is added to the clean
image, as the digital twin does, so the trajectory starts from :math:`x_0 + m^*` and the
network's estimate must carry the marker; the known :math:`m^*` is subtracted again before
the estimate is graded against :math:`x_0`. The marker-restriction operator :math:`V(\\cdot)` keeps only the
marker support, implemented with
:class:`spectramr.infrastructure.physics.vf_operators.MarkerPriorProjection`'s
diagonal mask. We penalise

.. math::

    \\beta(t)\\,\\bigl\\lVert V\\bigl(f_\\theta(x_{t_n}) - x_0\\bigr) - m^* \\bigr\\rVert_1

with a noise-gated weight

.. math::

    \\beta(t) = \\beta_0 \\, \\exp\\!\\bigl(-(\\sigma_t / \\sigma_{\\text{data}})^2\\bigr)

so the marker constraint is only imposed at low noise where the marker is
identifiable (large :math:`\\sigma_t` -> :math:`\\beta(t) \\to 0`).

Trivial limit
-------------
``beta0 = 0`` zeroes :math:`\\beta(t)` for all :math:`t`, so ``loss_vf_anchor``
is identically ``0`` and ``loss_total`` reduces to ``loss_consistency`` --
i.e. plain consistency distillation with no marker certificate.

No new YAML schema keys are introduced; all knobs are read from constructor
defaults (and may be overridden by attaching attributes before training).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
from spectramr.infrastructure.physics.virtual_fiducial import VirtualFiducial
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss

from .diffusion import DiffusionTrainingStrategy
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term
from .listed_loss_build import pair_term
from .ssl_views import ema_update
from .target_role_fold import target_role_computer
from .validation_rng import fixed_validation_draws


class VFConsistencyDistillationStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Few-step consistency distillation with a noise-gated VF anchor.

    Constructor-default knobs (set as instance attributes; no YAML keys):

    Attributes:
        beta0: Peak VF-anchor weight :math:`\\beta_0`. ``0`` => plain
            consistency distillation (anchor dropped).
        ema_decay: EMA decay for the teacher :math:`\\theta^-`.
        sigma_data: Data-noise scale :math:`\\sigma_{\\text{data}}` in the gate.
        num_consistency_steps: Number of trajectory knots ``N`` used to draw
            the adjacent pair :math:`(t_n, t_{n+1})`.
        vf_grid_spacing: Gaussian-grid spacing for the virtual fiducial.
        vf_im_size: ``(H, W)`` for the fiducial; inferred from the batch if
            left unset.
    """

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="vf_consistency_distillation")

    # parallel_compat: The EMA teacher is a frozen copy of the inner generator, updated on
    # every rank from the synchronised weights, so it needs no reduction.
    parallel_compat = frozenset({"replicated"})

    #: Loss ownership (issue #1918). MSE(student_pred, teacher_pred) is a DISTILLATION term against the
    #: teacher; declared ``losses.image_losses`` are folded onto the student's clean estimate against x0.
    required_losses: ClassVar[Mapping[str, str]] = {
        "consistency_matching": "image_losses",
        "noise_gated_anchor_l1": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"consistency_matching"})
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = True
    empty_loss_stack_is_design: ClassVar[bool] = True
    #: The student and teacher inputs are noised copies of ``target``;
    #: ``input_batch`` never reaches the network.
    synthesises_model_input: ClassVar[bool] = True

    #: Defaults applied when the heavyweight base init has run (training path).
    _DEFAULTS: ClassVar[dict[str, Any]] = {
        "beta0": 0.5,
        "ema_decay": 0.999,
        "sigma_data": 0.5,
        "num_consistency_steps": 4,
        "vf_grid_spacing": 16,
        "vf_im_size": None,
    }
    _step_computer = target_role_computer

    # ------------------------------------------------------------------ knobs
    def _knob(self, name: str) -> Any:
        if not hasattr(self, name):
            # Prefer the typed training.vf_consistency_distillation block
            # (validated); fall back to the documented default (pitfall #15 —
            # these were previously unconditionally the _DEFAULTS).
            # Sequential single getattrs (tolerate a bare instance with no
            # ``config`` and the optional paradigm sub-block) — not a chain.
            _cfg = getattr(self, "config", None)
            cfg = getattr(_cfg, "training", None)
            cfg = getattr(cfg, "vf_consistency_distillation", None)
            if cfg is not None and hasattr(cfg, name):
                setattr(self, name, getattr(cfg, name))
            else:
                setattr(self, name, self._DEFAULTS[name])
        return getattr(self, name)

    # -------------------------------------------------------------- EMA teacher
    def _materialize_owned_state(self, state: dict[str, Any]) -> None:
        """Rebuild the EMA teacher, which exists only after the first step, before restore."""
        super()._materialize_owned_state(state)
        gen = getattr(self.env, "generator", None)
        if "_ema_teacher" in state.get("modules", {}) and gen is not None:
            self._ensure_ema_teacher(gen)

    def _ensure_ema_teacher(self, student: torch.nn.Module) -> torch.nn.Module:
        """Create the frozen EMA teacher as a deepcopy of the student."""
        teacher = getattr(self, "_ema_teacher", None)
        if teacher is None:
            # The inner module: a copy of a DDP wrapper carries its process group and
            # prefixes every checkpoint key with ``module.``.
            teacher = copy.deepcopy(unwrap_model(student))
            for p in teacher.parameters():
                p.requires_grad_(False)
            teacher.eval()
            self._ema_teacher = teacher
        return teacher

    @torch.no_grad()
    def _update_ema(self, student: torch.nn.Module) -> None:
        """``theta^- <- decay * theta^- + (1 - decay) * theta`` (params+buffers)."""
        ema_update([self._ema_teacher], [unwrap_model(student)], float(self._knob("ema_decay")))

    # ------------------------------------------------------------- VF marker
    def _ensure_vf(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (and cache, per image size) the data-independent marker ``m*`` and its mask.

        Returns ``(marker, mask)`` both broadcastable to ``ref`` ([B,C,H,W]).
        The marker is a fixed Gaussian-grid probe -- it never sees the target.
        """
        h, w = self._knob("vf_im_size") or ref.shape[-2:]
        cached = getattr(self, "_vf_marker", None)
        if cached is not None and cached.shape[-2:] == (h, w):
            return self._vf_marker, self._vf_mask

        spacing = int(self._knob("vf_grid_spacing"))
        spacing = max(1, min(spacing, h, w))

        fiducial = VirtualFiducial(
            im_size=(h, w), grid_spacing=spacing, learnable=False
        ).to(ref.device)
        # Real-valued magnitude marker, [1, 1, H, W].
        marker = fiducial().abs().to(ref.dtype)
        # Marker support mask -> the restriction operator V(x) = mask * x,
        # realised via MarkerPriorProjection's diagonal mask buffer.
        mask = (marker > 0.05).to(ref.dtype)
        projector = MarkerPriorProjection(marker_mask=mask, marker_prior=marker).to(ref.device)
        # V(x) keeps only the marker region; equivalently mask out the rest.
        self._vf_marker = projector.prior  # ideal marker on the support
        self._vf_mask = projector.mask
        return self._vf_marker, self._vf_mask

    def _marker(self, ref: torch.Tensor) -> torch.Tensor | None:
        """The marker carried by the clean state, or ``None`` when the anchor is off."""
        if float(self._knob("beta0")) == 0.0:
            return None
        return self._ensure_vf(ref)[0].expand_as(ref)

    # --------------------------------------------------------------- gate
    def _beta_gate(self, sigma_t: torch.Tensor) -> torch.Tensor:
        """Noise-gated anchor weight :math:`\\beta_0 \\exp(-(\\sigma_t/\\sigma_d)^2)`."""
        beta0 = float(self._knob("beta0"))
        sigma_data = float(self._knob("sigma_data"))
        return beta0 * torch.exp(-((sigma_t / max(sigma_data, 1e-8)) ** 2))

    # ------------------------------------------------------------- main loss
    def _own_terms(self) -> tuple[LossTerm, ...]:
        def anchor(ctx: StepContext) -> torch.Tensor:
            """``||V(f_theta(x_{t_{n+1}}) - x0) - m*||_1``, noise-gated by beta(t)."""
            if ctx.prepared.batch_context["marker"] is None:
                return ctx.target.new_zeros((), dtype=ctx.prediction.output.dtype)
            beta = self._beta_gate(ctx.prepared.batch_context["t_now"])  # large sigma -> ~0
            return shared_loss("noise_gated_anchor_l1")(
                ctx.graded.pred, ctx.target, self._vf_mask, beta
            )

        return (
            pair_term(
                self,
                "loss_consistency",
                "consistency_matching",
                lambda ctx: (ctx.prediction.output, ctx.prediction.intermediates[0]),
            ),
            *self._live(Term("loss_vf_anchor", anchor, "noise_gated_anchor_l1")),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        gen = getattr(self.env, "generator", None)
        if gen is None or step.target_batch is None:
            missing = "a generator" if gen is None else "a target batch"
            raise ValueError(f"vf_consistency_distillation needs {missing}; neither loss can be formed.")

        # The prepared target, not ``batch["target"]``: it carries ``pre_loss_target``.
        x0 = step.target_batch
        b = x0.shape[0]
        dim_pad = [1] * (x0.dim() - 1)

        # Adjacent trajectory knots t_n < t_{n+1} on the PF trajectory.
        n_steps = int(self._knob("num_consistency_steps"))
        n_idx = torch.randint(0, n_steps, (b,), device=x0.device)
        t_next = ((n_idx + 1).float() / n_steps).view(b, *dim_pad)
        t_now = (n_idx.float() / n_steps).view(b, *dim_pad)

        # VP-style noise scales: sigma_t monotone in t (so the gate is meaningful).
        sigma_next = t_next
        sigma_now = t_now

        marker = self._marker(x0)
        clean = x0 if marker is None else x0 + marker

        noise = torch.randn_like(x0)
        x_next = clean + sigma_next * noise  # x_{t_{n+1}}

        # One deterministic solver step toward t_n (Euler on PF-ODE: rescale noise).
        x_hat_now = clean + sigma_now * noise  # x̂_{t_n}

        # Both forward inputs are formed here, so ``first_steps/input_prepared``
        # -- captured before the forward pass -- is the clean x0, not either of
        # them. Declare the real ones; the wrapper emits under ``diffusion_step``
        # (non-negotiable 14).
        #
        # ``model_input`` is the STUDENT's: it is the network being trained, and
        # the contract is about the tensor that receives gradient. The teacher is
        # a frozen EMA copy manufacturing targets under ``no_grad``, so its input
        # rides alongside under its own name -- distillation is a two-input
        # mechanism and an artifact showing one of them cannot show the noise
        # gap (sigma_next - sigma_now) the objective is built on.
        self._declare_model_input(
            {
                "model_input": x_next,
                "teacher_input": x_hat_now,
                "target": x0,
            },
            # Explicit and empty: the canonical keys are unioned in from the
            # config SSOT when the arm declares k-space, which is right here --
            # both inputs are x0 plus scaled noise, so they live in x0's domain.
            in_kspace_keys=set(),
            extra={
                "model_input_key": "model_input",
                "note": (
                    "Consistency distillation feeds the student x_{t_{n+1}} = "
                    "x0 + m + sigma_next * noise and the frozen EMA teacher "
                    "x_hat_{t_n} = x0 + m + sigma_now * noise (m: the fiducial, "
                    "absent when beta0 is 0) -- the SAME noise "
                    "draw at two adjacent trajectory knots. "
                    "'first_steps/input_prepared' is PRE-noising."
                ),
            },
        )

        return PreparedInputs(
            x_next,
            batch_context={
                "gen": gen,
                "teacher_input": x_hat_now,
                "t_next": t_next,
                "t_now": t_now,
                "marker": marker,
                "target": x0,
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        ctx = prepared.batch_context
        gen, t_next, t_now = ctx["gen"], ctx["t_next"], ctx["t_now"]
        x_hat_now = ctx["teacher_input"]
        x_next = prepared.model_input

        def _fwd(
            module: torch.nn.Module,
            x: torch.Tensor,
            t: torch.Tensor,
            *,
            takes_time: bool,
        ) -> torch.Tensor:
            """Dispatch on introspection (SAQ-001), never on ``except TypeError``.

            A ``TypeError`` raised *inside* the forward -- a shape bug, a bad
            kwarg deeper down -- is a real failure. Retrying it as ``module(x)``
            swallowed the traceback and trained a time-unconditioned student
            against a time-conditioned teacher, which converges to something and
            so never announces itself. ``takes_time`` is resolved per module
            because student and teacher need not share a signature.
            """
            return module(x, t.flatten()) if takes_time else module(x)

        # Student maps x_{t_{n+1}} -> origin.
        student_pred = _fwd(gen, x_next, t_next, takes_time=self._generator_accepts_time(gen))

        # EMA teacher maps the one-step point x̂_{t_n} -> origin (frozen target).
        # Resolved AFTER the student forward: `_ensure_ema_teacher` deep-copies
        # `gen` on first call, and a train-mode forward updates BatchNorm running
        # stats -- hoisting it above would hand step 0 a teacher with different
        # buffers.
        teacher = self._ensure_ema_teacher(gen)
        with torch.no_grad():
            teacher_pred = _fwd(
                teacher,
                x_hat_now,
                t_now,
                takes_time=self._generator_accepts_time(teacher),
            )
            # f(x, 0) = x is what ties the trajectory to the data; without it a network that
            # answers a constant has zero consistency loss.
            teacher_pred = torch.where(t_now == 0, x_hat_now, teacher_pred)

        return Prediction(student_pred, intermediates=[teacher_pred])

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        marker = prepared.batch_context["marker"]
        estimate = prediction.output if marker is None else prediction.output - marker
        # The teacher output is already formed, so the EMA update cannot move this step's target.
        self._update_ema(prepared.batch_context["gen"])
        return LossInputs(pred=estimate, target=prepared.batch_context["target"])

    # ------------------------------------------------------------- few-step sample
    def _generate_validation_prediction(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        **_: Any,
    ) -> torch.Tensor | None:
        """Validate with the declared few-step consistency sampler, not the parent reverse loop."""
        gen = unwrap_model(self.generator_model)
        n_steps = int(self._knob("num_consistency_steps"))
        if input_batch.shape != target_batch.shape:
            raise ValueError(
                f"vf_consistency_distillation validation starts from input + noise, but the input "
                f"{tuple(input_batch.shape)} and target {tuple(target_batch.shape)} differ in shape."
            )
        with fixed_validation_draws(target_batch.device, kwargs.get("batch_idx")):
            # Training's t=1 state is x0 + 1.0 * noise; the input stands in for the unseen x0.
            x_init = input_batch + torch.randn_like(target_batch)
            marker = self._marker(target_batch)
            if marker is None:
                return self.sample(gen, x_init, n_steps=n_steps)
            return self.sample(gen, x_init + marker, n_steps=n_steps) - marker

    @torch.no_grad()
    def sample(
        self,
        student_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x_init: torch.Tensor,
        n_steps: int = 1,
    ) -> torch.Tensor:
        """Few-step (1--4) consistency generation.

        Each step evaluates the consistency student to jump to the origin
        estimate, then (for multi-step refinement) re-noises to the next, lower
        sigma and repeats -- the standard multistep consistency sampler.

        Args:
            student_fn: The trained student :math:`f_\\theta`.
            x_init: Starting noisy tensor ``x_{t_N}`` ``[B, C, H, W]``.
            n_steps: Number of refinement steps, ``1 <= n_steps <= 4``.

        Returns:
            Generated tensor, same shape as ``x_init``.
        """
        if not (1 <= n_steps <= 4):
            raise ValueError(f"n_steps must be in [1, 4], got {n_steps}")

        b = x_init.shape[0]
        dim_pad = [1] * (x_init.dim() - 1)

        # Resolved once, outside the loop: `_generator_accepts_time` runs
        # `inspect.signature` and is uncached ("detect ONCE", per its docstring),
        # and `student_fn` is fixed for the whole call. Introspection rather than
        # `except TypeError` so a genuine in-forward TypeError propagates instead
        # of silently degrading every refinement step to an unconditioned call.
        takes_time = self._generator_accepts_time(student_fn)

        def _fwd(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return student_fn(x, t.flatten()) if takes_time else student_fn(x)

        # Descending sigma schedule from t=1 down to a small floor.
        sigmas = torch.linspace(1.0, 0.0, n_steps + 1, device=x_init.device)
        x = x_init
        out = x
        for k in range(n_steps):
            t = sigmas[k].expand(b).view(b, *dim_pad)
            out = _fwd(x, t)  # origin estimate
            if k < n_steps - 1:
                # Re-noise to the next (lower) sigma for refinement.
                sigma_next = sigmas[k + 1]
                x = out + sigma_next * torch.randn_like(out)
        return out

"""Cocycle-consistent unified cross-field operator (MICCAI MRIxFields2026, idea 4.2).

Task 3 (any-to-any) with a single conditioned generator whose anti-ensemble property
is *guaranteed* by an algebraic composition (cocycle) law rather than argued. The arm
extends the two-optimizer GAN machinery (:class:`GANTrainingStrategy`) — reusing its
closure-list ``train_step``, discriminator/optimizer wiring and metric reporting — and
swaps only the two closure bodies for the field-conditioned ``encode``/``render`` path
of :class:`FieldCocycleGenerator`.

The generator objective composes five grad-carrying terms (paired L1, latent-cycle,
cocycle, field-identity, hinge-adversarial) plus the builder-folded sharpening losses
(hfen/ms_ssim/lpips). Every term's weight is read from ``loop_state.loss_weight_overrides``
each step, so a top-level ``loss_schedule:`` block drives the curriculum
(``target: adversarial`` warm-up, then ``target: cocycle_consistency`` ramp). The
cocycle residual is stamped as ``last_cocycle_residual`` / ``loss_cocycle`` so the
mechanism is measured (Corollary 5, pitfall #16), and the ``field_cocycle_*`` Tier-1
guards keep the trivial ``G=Id`` solution and per-field routing out.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, ClassVar, NamedTuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import has_buffers_or_dropout
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import (
    Term,
    ValueTerm,
    shared_parts,
)
from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.utils.training_utils import (
    clamp_to_range,
    output_range_enforced,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.generators.field_cocycle_generator import FieldCocycleGenerator
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.gan_loss_library import shared_gan_loss
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import canonical_loss_name

_N_CONTRAST = 3  # T1w, T2w, T2-FLAIR (mirrors AnatomyFieldRenderer / _CONTRAST_INDEX)
# Discriminator conditioning planes = 1 normalised log-field + one-hot contrast, i.e.
# ``1 + _N_CONTRAST`` (the discriminator's ``cond_channels`` in the YAML). Built inline
# in ``_field_contrast_cond`` from ``_N_CONTRAST``.
_SUPPORTED_GAN_LOSSES = ("hinge", "lsgan", "vanilla", "gan", "bce")


def _disc_adv_loss(loss_type: str, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Discriminator adversarial loss (real should score high, fake low)."""
    if loss_type == "hinge":
        real_l, fake_l = shared_gan_loss("gan_hinge").compute_discriminator_loss(real, fake)
        return real_l + fake_l
    if loss_type == "lsgan":
        real_l, fake_l = shared_gan_loss("gan_lsgan").compute_discriminator_loss(real, fake)
        return 0.5 * (real_l + fake_l)
    if loss_type in ("vanilla", "gan", "bce"):
        real_l, fake_l = shared_gan_loss("gan_standard").compute_discriminator_loss(real, fake)
        return real_l + fake_l
    raise ValueError(  # pitfall #9/#15: unimplemented type must fail loudly
        f"field_cocycle: unsupported losses.gan.gan_loss_type={loss_type!r}; "
        f"supported: {_SUPPORTED_GAN_LOSSES} (wgan-gp needs a gradient penalty this "
        "arm does not wire)."
    )


def _gen_adv_loss(loss_type: str, fake: torch.Tensor) -> torch.Tensor:
    """Generator adversarial loss (fake should fool the discriminator)."""
    if loss_type == "hinge":
        return shared_gan_loss("gan_hinge").compute_generator_loss(fake)
    if loss_type == "lsgan":
        return 0.5 * shared_gan_loss("gan_lsgan").compute_generator_loss(fake)
    if loss_type in ("vanilla", "gan", "bce"):
        return shared_gan_loss("gan_standard").compute_generator_loss(fake)
    raise ValueError(
        f"field_cocycle: unsupported losses.gan.gan_loss_type={loss_type!r}; "
        f"supported: {_SUPPORTED_GAN_LOSSES}."
    )


class _Renders(NamedTuple):
    """The latent of the source, its re-encoding, and the identity and composed renders."""

    q: torch.Tensor
    q_again: torch.Tensor
    x_id: torch.Tensor
    x_mt: torch.Tensor


class FieldCocycleTranslationStrategy(GANTrainingStrategy):
    """Adversarial cocycle-consistent unified cross-field translator (idea 4.2)."""

    capabilities = StrategyCapabilities(
        paradigm="field_cocycle",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_family: ClassVar[str | None] = None
    inference_requires: ClassVar[str | None] = (
        "Its generator requires the source and target field strengths of each sample, "
        "which infer does not pass."
    )

    # parallel_compat: Calls generator.encode and generator.render outside the wrapped
    # forward, so DDP/ZeRO reduce no gradient for them and FSDP reads a shard.
    parallel_compat = frozenset()

    #: Loss ownership (mrixfields review 2026-09-03): folds the builder's other declared entries (calls the fold or the parent path).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(
        {"cocycle_consistency", "field_identity", "l1", "latent_cycle"}
    )
    folds_image_losses: ClassVar[bool | None] = True

    #: Its generator step builds its own components and never calls the loss computer.
    forwards_loss_components: ClassVar[bool] = False

    # AnatomyFieldRenderer conditions the FiLM on these axes; declared so the
    # conditioning audit passes (mirrors ReconstructionTrainingStrategy).
    _SUPPORTED_CONDITION_SOURCES = ("field_strength", "contrast_id")

    #: Registered losses computed INLINE by ``_build_generator_closure`` above. They
    #: are declared on ``losses.image_losses`` so a ``loss_schedule`` rule can resolve
    #: a base weight through the loss-weight SSOT (which sees only ``losses.*``); the
    #: fold must therefore skip them or every term would be counted twice.

    def _setup_strategy_specific_components(self) -> None:
        # Reuse the GAN adversarial setup (UnifiedGANLossComputer, metric reporters,
        # _step_counter) but accept the field_cocycle mode.
        self.setup_adversarial()
        self._step_counter = 0

        cfg = getattr(self.config.training, "field_cocycle", None)

        def _get(name: str, default: float) -> float:
            return float(getattr(cfg, name, default)) if cfg is not None else default

        self._reference_field = _get("reference_field_tesla", 3.0)
        self._field_min = _get("field_min_tesla", 0.1)
        self._field_max = _get("field_max_tesla", 7.0)
        self._cocycle_weight = _get("cocycle_weight", 1.0)
        self._identity_weight = _get("identity_weight", 0.5)
        self._latent_cycle_weight = _get("latent_cycle_weight", 0.1)
        self._adversarial_weight = _get("adversarial_weight", 1.0)
        self._detach_inner = bool(getattr(cfg, "detach_inner", False)) if cfg else False
        self._contrast_conditioning = (
            bool(getattr(cfg, "contrast_conditioning", True)) if cfg else True
        )

        # gan_loss_type is a real, validated knob (#15): read it and RAISE on an
        # unimplemented value rather than silently computing hinge.
        gan_cfg = self.config.losses.gan if self.config.losses is not None else None
        self._gan_loss_type = str(getattr(gan_cfg, "gan_loss_type", "hinge") or "hinge").lower()
        if self._gan_loss_type not in _SUPPORTED_GAN_LOSSES:
            raise ValueError(
                f"field_cocycle: unsupported losses.gan.gan_loss_type="
                f"{self._gan_loss_type!r}; supported: {_SUPPORTED_GAN_LOSSES}."
            )
        # A declared GAN block with the term switched off owns the weight: no fallback to the training block.
        self._adversarial_disabled = gan_cfg is not None and not getattr(gan_cfg, "enable_adversarial", False)
        # R1 is NOT wired into the field-conditioned hinge closures (the base
        # UnifiedGANLossComputer R1 path is bypassed). Reading r1_interval and doing
        # nothing would be a silent no-op (#15) that lets a copied arm expect
        # discriminator regularisation it never gets, inviting adversarial collapse —
        # so fail loud instead of degrading.
        r1_interval = int(getattr(gan_cfg, "r1_interval", 0) or 0)
        if r1_interval > 0:
            raise ValueError(
                "field_cocycle does not implement R1 discriminator regularisation "
                f"(its closures compute the raw {self._gan_loss_type} term directly); "
                f"got losses.gan.r1_interval={r1_interval}. Set r1_interval: 0."
            )

        # Registered loss modules ARE the runtime path (weight applied by the strategy
        # from the curriculum; module weight stays 1.0). Keeps them non-facade.
        self._cocycle_loss = create_loss("cocycle_consistency", weight=1.0)
        self._identity_loss = create_loss("field_identity", weight=1.0)
        self._latent_cycle_loss = create_loss("latent_cycle", weight=1.0)

        # Exposure contract (Corollary 5): the last measured epsilon_coc.
        self.last_cocycle_residual: torch.Tensor | None = None
        # The residual that actually discriminates the method from the G=Id facade:
        # ||G(x;s,t) - G(x;s,s)||. See docs/lean/MRIxFields/MRIxFields/Cocycle.lean.

        # Mapping-like batch captured by ``train_step`` so the closures can read the
        # field/contrast scalars the GAN unpack path drops. The training loop wraps the
        # dict batch in a TrainingBatch dataclass before train_step, so this is a
        # ``.get()``-able TrainingBatch at runtime, not a dict.
        self._current_batch: Any = None

        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                "FieldCocycleTranslationStrategy: ref="
                f"{self._reference_field}T range=[{self._field_min},{self._field_max}]T "
                f"w(coc={self._cocycle_weight},id={self._identity_weight},"
                f"lat={self._latent_cycle_weight},adv={self._adversarial_weight}) "
                f"gan={self._gan_loss_type} detach_inner={self._detach_inner}"
            )

    # ------------------------------------------------------------------ helpers

    def _term_weight(self, name: str, training_block_weight: float) -> float:
        """``losses.*`` owns a declared term (schedule applied); the training block owns the rest."""
        if name == "adversarial" and getattr(self, "_adversarial_disabled", False):
            return 0.0
        if canonical_loss_name(name) in self._weight_table:
            return self._live_or_static_weight(name, training_block_weight)
        return self._scheduled().get(name, training_block_weight)

    def _l1_weight(self) -> float:
        """The live ``losses.*`` l1 weight; 1.0 undeclared, since no training-block knob exists."""
        return self._live_loss_weight("l1") if self._live_weight_is_declared("l1") else 1.0

    def _scheduled(self) -> dict[str, float]:
        """Curriculum overrides published to loop_state each step (empty if none)."""
        return scheduled_overrides(self)

    def _field_contrast_cond(
        self, ref: torch.Tensor, b_field: torch.Tensor, cid: torch.Tensor | None
    ) -> torch.Tensor:
        """``[B, 1+_N_CONTRAST, H, W]`` discriminator conditioning planes.

        A normalised log-field plane (in ``[0, 1]`` over the configured range) plus
        the contrast one-hot, broadcast spatially and concatenated to the image.
        """
        b, _, h, w = ref.shape
        lf = torch.log(b_field.reshape(-1, 1).float().clamp_min(1e-6))
        lo, hi = math.log(self._field_min), math.log(self._field_max)
        t = ((lf - lo) / (hi - lo)).clamp(0.0, 1.0)  # [B, 1]
        field_plane = t.view(b, 1, 1, 1).expand(b, 1, h, w)
        if self._contrast_conditioning and cid is not None:
            seq = F.one_hot(cid.long().reshape(-1), _N_CONTRAST).to(ref.dtype)
        else:
            seq = torch.zeros(b, _N_CONTRAST, device=ref.device, dtype=ref.dtype)
        contrast_planes = seq.view(b, _N_CONTRAST, 1, 1).expand(b, _N_CONTRAST, h, w)
        return torch.cat([field_plane, contrast_planes], dim=1)

    def _sample_intermediate_field(self, b_t: torch.Tensor) -> torch.Tensor:
        """Log-uniform intermediate field ``m`` per sample (distinct from ``t`` a.s.)."""
        n = b_t.reshape(-1).shape[0]
        lo, hi = math.log(self._field_min), math.log(self._field_max)
        u = torch.rand(n, device=b_t.device, dtype=torch.float32)
        return torch.exp(lo + u * (hi - lo))

    def _batch_fields(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Resolve (source field, target field, contrast id) from the stashed batch."""
        batch = self._current_batch or {}
        b_t = batch.get("field_strength_target")
        b_s = batch.get("field_strength")
        if b_t is None or b_s is None:
            raise ValueError(
                "FieldCocycleTranslationStrategy needs 'field_strength' (source) and "
                "'field_strength_target' in the batch (set "
                "data.expose_field_strength_target on the mrixfields dataset)."
            )
        b_t = b_t.to(device)
        b_s = b_s.to(device)
        cid = batch.get("contrast_id")
        cid = cid.to(device) if (cid is not None and self._contrast_conditioning) else None
        return b_s, b_t, cid

    #: ``(q, x_hat)`` of this batch, made with gradients by the critic step.
    _direct_pass: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _direct(
        gen: Any,
        x: torch.Tensor,
        b_s: torch.Tensor,
        b_t: torch.Tensor,
        cid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = gen.encode(x, b_s)
        return q, gen.render(q, b_t, cid)

    @staticmethod
    def _shares_direct_pass(gen: nn.Module) -> bool:
        """Whether both steps may use one direct pass: only where the result is identical."""
        return (
            torch.is_grad_enabled()
            and type(gen) is FieldCocycleGenerator
            and not torch.is_autocast_enabled(next(gen.parameters()).device.type)
            and not has_buffers_or_dropout(gen)
        )

    # ------------------------------------------------------------------ train_step

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        iteration: int = 0,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        # Capture the mapping-like batch so the closures can read the field/contrast
        # scalars the GAN unpack path discards (it returns only input/target tensors).
        # The loop passes a TrainingBatch (a @dataclass with .get(), NOT a dict), so
        # guard on ``.get`` rather than ``isinstance(dict)`` — the dict-only guard left
        # _current_batch=None and crashed every field_cocycle step at iteration 0.
        self._current_batch = batch if hasattr(batch, "get") else None
        self._direct_pass = None
        return super().train_step(
            batch,
            epoch,
            input_batch=input_batch,
            target_batch=target_batch,
            iteration=iteration,
            **kwargs,
        )

    def _train_discriminator_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        discriminator: nn.Module,
        epoch: int,
        iteration: int,
        losses_dict: dict[str, Any] | None = None,
    ) -> Any:
        gen = self.env.generator
        b_s, b_t, cid = self._batch_fields(target_batch.device)

        def d_closure() -> torch.Tensor:
            if isinstance(discriminator, nn.Module):
                discriminator.requires_grad_(True)
            if self._shares_direct_pass(gen):
                if self._direct_pass is None:
                    self._direct_pass = self._direct(gen, input_batch, b_s, b_t, cid)
                x_hat = self._direct_pass[1].detach()
            else:
                with torch.no_grad():
                    _, x_hat = self._direct(gen, input_batch, b_s, b_t, cid)
            if output_range_enforced(self.config):  # the image the generator step scores
                x_hat = clamp_to_range(x_hat, enable=True, telemetry=False)
            cond_t = self._field_contrast_cond(target_batch, b_t, cid)
            real_logits = discriminator(torch.cat([target_batch, cond_t], dim=1))
            fake_logits = discriminator(torch.cat([x_hat, cond_t], dim=1))
            d_total = _disc_adv_loss(self._gan_loss_type, real_logits, fake_logits)
            with torch.no_grad():
                self._last_step_metrics["d_total_loss"] = d_total.detach()
            return d_total

        return d_closure

    def _train_generator_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        discriminator: nn.Module,
        epoch: int,
        iteration: int,
    ) -> Any:
        fields = self._batch_fields(target_batch.device)

        def g_closure() -> torch.Tensor:
            if isinstance(discriminator, nn.Module):
                discriminator.requires_grad_(False)
            losses = self._compute_losses_impl(
                input_batch, target_batch, epoch, fields=fields, discriminator=discriminator
            )
            self.last_field_sensitivity = losses["field_sensitivity"]
            self.last_cocycle_residual = losses["cocycle_residual"]
            with torch.no_grad():
                self._last_step_metrics.update({k: v.detach() for k, v in losses.items()})
                if hasattr(self, "_compute_training_metrics"):
                    train_metrics = self._compute_training_metrics(
                        pred=self._last_prediction,
                        target=target_batch,
                        config=self.config,
                        current_step=resolve_loop_iteration(self),
                    )
                    self._last_step_metrics.update(
                        {
                            k: v.detach() if isinstance(v, torch.Tensor) else v
                            for k, v in train_metrics.items()
                        }
                    )
            return losses["g_total_loss"]

        return g_closure

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """Fidelity, latent cycle, cocycle, identity, critic; then the anti-facade columns.

        A zero cocycle residual certifies nothing: the field-blind autoencoder, G = Id,
        drives every residual to zero (``IsFacade.all_residuals_zero`` in
        MRIxFields/Cocycle.lean). What separates the method from it is whether the render
        moves with the target field alone: ``field_sensitivity = |G(x; s,t) - G(x; s,s)|``,
        which ``fieldSensitivity_ge_of_fidelity`` bounds below by
        ``field_sensitivity_floor = field_gap_delta - eps_fid - eps_id``. A run whose
        sensitivity stays near 0 under a large gap has collapsed.
        """
        part = shared_parts(self._residuals)
        # The scheduled weight supersedes the static config weight.
        w_latent = self._term_weight("latent_cycle", self._latent_cycle_weight)
        w_identity = self._term_weight("field_identity", self._identity_weight)
        w_adversarial = self._term_weight("adversarial", self._adversarial_weight)
        monitored = (
            "cocycle_residual",
            "field_sensitivity",
            "field_gap_delta",
            "field_sensitivity_floor",
        )
        return (
            ValueTerm("loss_fidelity", part("fidelity"), self._l1_weight()),
            Term("loss_latent_cycle", part("latent_cycle"), w_latent),
            Term("loss_cocycle", part("cocycle_residual"), self._cocycle_term_weight()),
            Term("loss_field_identity", part("identity"), w_identity),
            Term("g_adversarial", self._adversarial, w_adversarial),
            *(Term(name, part(name), None) for name in monitored),
        )

    def _cocycle_term_weight(self) -> float:
        return self._term_weight("cocycle_consistency", self._cocycle_weight)

    def _residuals(self, ctx: StepContext) -> dict[str, torch.Tensor]:
        made = cast(_Renders, ctx.prediction.intermediates)
        x_hat, target = ctx.graded.pred, cast(torch.Tensor, ctx.graded.target)
        source = ctx.prepared.model_input
        fidelity = shared_loss("l1")(x_hat, target)
        identity = self._identity_loss(made.x_id, source)
        with torch.no_grad():
            gap = torch.mean(torch.abs(target - source))
            sensitivity = torch.mean(torch.abs(x_hat - made.x_id))
        return {
            "fidelity": fidelity,
            "latent_cycle": self._latent_cycle_loss(made.q_again, made.q),
            # Detached target: the composite is pulled to the fidelity-supervised branch.
            "cocycle_residual": self._cocycle_loss(made.x_mt, x_hat.detach()),
            "identity": identity,
            "field_sensitivity": sensitivity,
            "field_gap_delta": gap,
            "field_sensitivity_floor": gap - fidelity.detach() - identity.detach(),
        }

    def _adversarial(self, ctx: StepContext) -> torch.Tensor:
        _, b_t, cid = ctx.prepared.batch_context["fields"]
        cond = self._field_contrast_cond(ctx.graded.pred, b_t, cid)
        scores = ctx.step.extras["discriminator"](torch.cat([ctx.graded.pred, cond], dim=1))
        return _gen_adv_loss(self._gan_loss_type, scores)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        context = {"target": step.target_batch, "fields": step.extras["fields"]}
        return PreparedInputs(step.input_batch, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """``x_hat = G(x; s, t)`` and every other render the terms compare it with."""
        gen, source = self.env.generator, prepared.model_input
        b_s, b_t, cid = prepared.batch_context["fields"]
        q, x_hat = self._direct_pass or self._direct(gen, source, b_s, b_t, cid)
        self._direct_pass = None
        if output_range_enforced(self.config):
            x_hat = clamp_to_range(x_hat, enable=True, telemetry=False)
        q_again = gen.encode(x_hat, b_t)
        x_id = gen.render(q, b_s, cid)  # G(x; s, s)
        b_m = self._sample_intermediate_field(b_t)
        # At weight 0 the residual is only logged, so its renders need no backward.
        with nullcontext() if self._cocycle_term_weight() else torch.no_grad():
            x_m = gen.render(q, b_m, cid)
            inner = x_m.detach() if self._detach_inner else x_m
            x_mt = gen.render(gen.encode(inner, b_m), b_t, cid)
        return Prediction(x_hat, intermediates=_Renders(q, q_again, x_id, x_mt))

    # The declared sharpening losses (hfen, ms_ssim, lpips) are folded: no GAN computer.
    _step_pair = InlineObjectiveMixin._step_pair
    _step_computer = InlineObjectiveMixin._step_computer

    # ------------------------------------------------------------------ validation

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation-image prediction = render at the sample's target field.

        Without this the pipeline's visual-capture seam falls through to its
        unconditional fallback ``generator(input_batch)``, which
        :class:`FieldCocycleGenerator` rejects (``field_strength`` is keyword-only and
        required). That raise is caught and logged as a warning, so the run keeps
        going and simply saves NO validation image — the 2026-07-23 sweep produced 49
        such warnings and zero pictures across an 8-hour ``ablate_cocycle`` run while
        reporting ``status: OK``. Mirrors
        :meth:`CrossFieldTranslationStrategy._validation_forward` (pitfall #16: the
        image must show the actually-translated output, not a fieldless call).
        """
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None or b_s is None:
            raise ValueError(
                "FieldCocycleTranslationStrategy validation requires per-sample "
                "'field_strength' (source) and 'field_strength_target'. Set "
                "data.expose_field_strength_target on the mrixfields dataset. Got "
                f"field_strength={b_s!r}, field_strength_target={b_t!r}."
            )
        cid = (
            batch_context.get("contrast_id", kwargs.get("contrast_id"))
            if getattr(self, "_contrast_conditioning", True)
            else None
        )
        gen = self.env.generator
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        out = gen.render(gen.encode(x0, b_s), b_t, cid)
        if output_range_enforced(self.config):
            out = clamp_to_range(out, enable=True, telemetry=False)
        return out

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        field_strength_target: Any = None,
        field_strength: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Field-conditioned validation: render at the sample's target field.

        Declaring ``field_strength_target`` / ``field_strength`` / ``contrast_id``
        makes the pipeline's gated validation seam forward them (it only passes a batch
        key whose name literally appears in this signature — see
        ``_VALIDATION_FORWARD_FIELDS`` in ``pipelines/train.py``). Reuses the inherited
        GAN metric helpers so no metric math is duplicated (pitfall #18: the metric
        scores the translated image, not a fieldless generator call).

        ``field_strength`` (the SOURCE field) is what makes the anti-facade certificate
        computable at validation: it lets us render ``G(x; s, s)`` alongside
        ``G(x; s, t)`` and report how far apart they are.
        """
        if input_batch is None or target_batch is None:
            return {}
        if field_strength_target is None or field_strength is None:
            raise ValueError(
                "FieldCocycleTranslationStrategy validation requires per-sample "
                "'field_strength' (source) and 'field_strength_target'. Set "
                "data.expose_field_strength_target on the mrixfields dataset."
            )
        b_t = field_strength_target.to(input_batch.device)
        b_s = field_strength.to(input_batch.device)
        cid = (
            contrast_id.to(input_batch.device)
            if (contrast_id is not None and self._contrast_conditioning)
            else None
        )

        self.generator_model.eval()
        gen = self.env.generator
        q = gen.encode(input_batch, b_s)
        hr_fakes = gen.render(q, b_t, cid)
        if output_range_enforced(self.config):
            hr_fakes = clamp_to_range(hr_fakes, enable=True, telemetry=False)

        val_config = getattr(self.config, "validation", None)
        compute_img_metrics = bool(
            (val_config.scoring.enable_image_metrics if val_config else True)
            if val_config is not None
            else True
        )
        metrics: dict[str, float] = {}
        if compute_img_metrics:
            views = self._metric_transform_views(hr_fakes, target_batch, val_config)
            metrics.update(views.compute(self.validation_metrics_computer))

        # Anti-facade certificate at validation (MRIxFields/Cocycle.lean). A field-blind
        # G = Id scores a PERFECT cocycle_residual, so that residual cannot certify the
        # single-model claim. What separates method from facade is whether the render
        # MOVES when only the target field moves:
        #     field_sensitivity = ||G(x; s,t) - G(x; s,s)||
        # whose certified floor is delta - eps_fid - eps_id, with delta = ||y_t - x||
        # (`fieldSensitivity_ge_of_fidelity`). A run reporting field_sensitivity ~ 0
        # against a large field_gap_delta has collapsed, whatever its cocycle_residual
        # says.
        x_id = gen.render(q, b_s, cid)
        mae = shared_metric("mae", hr_fakes.device)
        floor = shared_metric("conditioning_sensitivity_lower_bound", hr_fakes.device)(
            hr_fakes, target_batch, source=input_batch, identity=x_id
        )
        delta = mae(target_batch, input_batch)
        metrics["field_sensitivity"] = float(mae(hr_fakes, x_id).item())
        metrics["field_gap_delta"] = float(delta.item())
        metrics["field_sensitivity_floor"] = float(floor.item())

        disc_scores: dict[str, float] = {}
        if self.env.discriminator is not None:
            disc = cast(nn.Module, self.env.discriminator)
            cond_t = self._field_contrast_cond(target_batch, b_t, cid)
            real = disc(torch.cat([target_batch, cond_t], dim=1))
            fake = disc(torch.cat([hr_fakes, cond_t], dim=1))
            # Python floats: HeldOutPass._tally compares only float scores, so a tensor would go untallied.
            disc_scores = {
                "real_score": real.mean().detach().item(),
                "fake_score": fake.mean().detach().item(),
            }

        validation_results = {**metrics, **disc_scores}
        self._log_validation_images_to_tensorboard(
            predictions=hr_fakes,
            targets=target_batch,
            inputs=input_batch,
            metrics=validation_results,
        )
        return validation_results

"""SPECTRA test-time adaptation (TTA) training strategy (plan §D).

The *only* training-flavoured SPECTRA workstream. Full on-device training is a
major undertaking; the near-term, defensible use case is **lightweight
test-time adaptation for field/scanner shift**: freeze the pre-trained
backbone, adapt only the normalization / adapter parameters per subject with a
self-supervised k-space-consistency objective.

Why freeze the backbone (the load-bearing design choice)
--------------------------------------------------------
The inference→training memory multiplier is dominated by retained activations,
gradients, master weights and Adam moments — a 4–10×+ blow-up that a 2 MB GLB
cannot hold. Freezing the backbone collapses the gradient and moment terms from
``|W|`` to ``|W_adapter| ≪ |W|``, keeping the multiplier bounded so adaptation
fits the inference datapath. The ``tta_adapter_only`` Tier-1 check enforces this
at config time; this strategy enforces it at runtime via ``requires_grad``.

This is a host prototype of the paradigm.
"""

from __future__ import annotations

from typing import Any, ClassVar, cast

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.core.seeding import generator_from_seed
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.optimization.tto.weight_objectives import (
    gamma_seed,
    require_step_budget,
    resolve_objective,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput, accepts_step_io
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import LossTerm, Prediction, PreparedInputs
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.trainable_selection import (
    select_parameter_names,
    set_trainable,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.kspace_consistency_tta_loss import KspaceConsistencyTTALoss
from spectramr.models.losses.registry import create_loss

# Parameter-name fragments whose modules carry the *adaptable* parameters under
# the freeze-the-backbone discipline: normalization layers (instance/group/batch
# norm affine params) and any module explicitly named "adapter". Everything else
# is frozen.
_ADAPTABLE_NAME_HINTS: tuple[str, ...] = (
    "norm",
    "bn",
    "gn",
    "instancenorm",
    "groupnorm",
    "adapter",
)


def _is_adaptable_param(name: str) -> bool:
    """A parameter is adaptable iff its qualified name names a norm/adapter module."""
    lname = name.lower()
    return any(hint in lname for hint in _ADAPTABLE_NAME_HINTS)


class SpectraTestTimeAdaptationStrategy(InlineObjectiveMixin, BaseTrainingStrategy, KspaceMixin):
    """Freeze-backbone, adapt-norm test-time adaptation with a self-supervised
    k-space-consistency objective.

    On construction the backbone is frozen except for normalization / adapter
    parameters (``requires_grad`` toggled per name). ``_compute_losses_impl``
    runs a forward pass and scores the reconstruction against the *measured*
    k-space via :class:`KspaceConsistencyTTALoss` — no ground-truth target is
    used, which is what makes this single-subject self-supervised.

    Config is read from ``training.spectra_tta`` (a :class:`SpectraTTAConfig`
    block); when absent, documented defaults apply so the audit/probe path still
    exercises the gradient.

    Args:
        env: The :class:`TrainingEnvironment` (carries ``.generator``).
        lambda_consistency: Weight on the k-space consistency term.
        freeze_backbone: When True (default), freeze every parameter that is not
            a norm/adapter parameter. Set False only to debug.
    """

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    @classmethod
    def converts_loader_target(cls, config: object) -> bool:
        """The loss derives the measured k-space from the image target itself."""
        return True

    # Computes its own objective: of `losses:` it reads the objective's own entry only.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False
    # train_step wraps super().train_step, so the declared chains and the width guard still run.
    delegates_to_base_train_step: ClassVar[bool] = True

    #: Validation keys this strategy's own ``validation_step`` writes (cohort
    #: review 2026-09-02, T0.5); ``validation.scoring.compute`` may name them.
    capabilities = StrategyCapabilities(
        paradigm="spectra_tta",
        emitted_metrics=frozenset({"val_kspace_consistency_tta"}),
        lifecycle_stage=LifecycleStage.ADAPT,
        required_witnesses=("adapt_stage_declares_parent",),
    )

    def __init__(
        self,
        env: Any | None = None,
        lambda_consistency: float = 1.0,
        freeze_backbone: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)
        self.lambda_consistency = float(lambda_consistency)
        self.freeze_backbone = bool(freeze_backbone)
        cfg = getattr(self.env, "config", None) if self.env is not None else None
        tta_cfg = cfg.training.spectra_tta if cfg is not None else None
        if cfg is not None and tta_cfg is None:
            raise ValueError(
                "SpectraTestTimeAdaptationStrategy requires a training.spectra_tta block; "
                "write the schema defaults out explicitly."
            )
        if tta_cfg is not None:
            self.lambda_consistency = float(tta_cfg.lambda_consistency)
            self.freeze_backbone = bool(tta_cfg.freeze_backbone)
        self.consistency_loss = cast(
            KspaceConsistencyTTALoss,
            create_loss("kspace_consistency_tta", weight=self.lambda_consistency),
        )
        if tta_cfg is None:
            tta_cfg = SpectraTTAConfig(
                lambda_consistency=self.lambda_consistency, freeze_backbone=self.freeze_backbone
            )
        self.objective = resolve_objective(tta_cfg.objective)(tta_cfg, self.consistency_loss)
        self._split_generator = generator_from_seed(gamma_seed(tta_cfg))
        self._check_objective_prerequisites(cfg)
        if self.freeze_backbone or not self.objective.updates_weights:
            self.apply_backbone_freeze()

    @classmethod
    def config_required_losses(cls, settings: Any) -> dict[str, str]:
        """The loss of the objective this arm adapts on."""
        block = getattr(settings.training, "spectra_tta", None)
        name = None if block is None else resolve_objective(block.objective).required_loss
        return {} if name is None else {name: "kspace_losses"}

    def _check_objective_prerequisites(self, cfg: Any) -> None:
        """Refuse at construction what the objective cannot run on (rule 3: no silent default)."""
        if cfg is None:
            return
        if self.objective.needs_image_input and cfg.model.input_type != "image":
            raise ValueError(
                f"tta objective {self.objective.name!r} feeds the generator a zero-filled image; "
                f"model.input_type is {cfg.model.input_type!r}."
            )
        if self.objective.needs_step_budget:
            require_step_budget(cfg.training.max_iterations)
        if not self.objective.updates_weights:
            self.objective.require_applicable(self.env.generator)

    # ------------------------------------------------------------------
    # Freeze discipline (the bounded-memory guarantee)
    # ------------------------------------------------------------------
    def apply_backbone_freeze(self) -> dict[str, int]:
        """Freeze every non-adaptable parameter; leave norm/adapter params trainable.

        Returns a small accounting dict (``trainable`` / ``frozen`` counts) so
        callers and tests can assert the freeze actually took effect.
        """
        gen = getattr(self.env, "generator", None) if self.env is not None else None
        if gen is None or not hasattr(gen, "named_parameters"):
            return {"trainable": 0, "frozen": 0}
        total = sum(1 for _ in gen.parameters())
        if total == 0:
            return {"trainable": 0, "frozen": 0}
        if not self.objective.updates_weights:
            set_trainable(gen, False)
            return {"trainable": 0, "frozen": total}
        adapt = [n for n, _ in gen.named_parameters() if _is_adaptable_param(n)]
        select_parameter_names(gen, adapt)
        return {"trainable": len(adapt), "frozen": total - len(adapt)}

    def adapter_parameters(self) -> list[torch.nn.Parameter]:
        """The trainable (norm/adapter) parameters — what the optimizer should see."""
        gen = getattr(self.env, "generator", None) if self.env is not None else None
        if (
            gen is None
            or not hasattr(gen, "named_parameters")
            or not self.objective.updates_weights
        ):
            return []
        return [p for n, p in gen.named_parameters() if _is_adaptable_param(n)]

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """An objective that updates no weight runs its forward here and hands the loop no step."""
        configs = super().train_step(batch, epoch, input_batch, target_batch, **kwargs)
        if self.objective.updates_weights:
            return configs
        with torch.no_grad():
            for config in configs:
                config["closure"]()
        return []

    # ------------------------------------------------------------------
    # Self-supervised adaptation objective
    # ------------------------------------------------------------------
    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """One self-supervised TTA step.

        The input batch is the (undersampled) reconstruction input; the measured
        k-space used as the consistency target and the sampling ``mask`` come from
        the kwargs or the batch (``measured_kspace`` / ``mask``); both are required.
        """
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        # ``kspace`` is an image-domain alias in the subject builder; only measured_kspace is k-space.
        measured_kspace = step.extras.get("kspace")
        if measured_kspace is None:
            measured_kspace = read_batch_field(batch, "measured_kspace")
        mask = step.extras.get("mask")
        if mask is None:
            mask = read_batch_field(batch, "mask")
        if measured_kspace is None or mask is None:
            raise ValueError(
                "spectra_tta requires the measured k-space (batch['measured_kspace']) and the "
                "sampling mask (batch['mask']); without them the consistency target would be "
                "fft2c(target) over all of k-space, which is supervised, not self-supervised."
            )
        context = {"measured_kspace": measured_kspace, "mask": mask}
        return PreparedInputs(step.input_batch, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """The objective runs its own forward, so its value is what the step predicts."""
        context = prepared.batch_context
        dc = self.objective.loss(
            self.env.generator,
            prepared.model_input,
            context["measured_kspace"],
            context["mask"],
            self._split_generator,
        )
        return Prediction(dc)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        objective = self.objective
        return (Term(objective.loss_key, lambda ctx: ctx.graded.pred, objective.required_loss),)

    @accepts_step_io
    @torch.no_grad()
    def validation_step(self, batch: Any, **kwargs: Any) -> dict[str, float]:
        input_batch, target_batch = self._unpack_batch(batch)
        input_batch = validation_prepared_input(self, input_batch)
        input_batch, target_batch = self._validation_chained_pair(input_batch, target_batch)
        self.env.generator.eval()
        predictions = self.env.generator(input_batch)
        from spectramr.infrastructure.physics.fft_ops import fft2c

        measured_kspace = fft2c(self.consistency_loss._to_complex(target_batch))
        dc = self.consistency_loss(predictions, measured_kspace)
        metrics = {"val_kspace_consistency_tta": float(dc.item())}
        if self.objective.holdout_validation:
            measured, mask = (read_batch_field(batch, k) for k in ("measured_kspace", "mask"))
            if measured is None or mask is None:
                raise ValueError("ssdu_holdout validation needs batch['measured_kspace'] and batch['mask'].")
            held = self.objective.validation_metrics(self.env.generator, measured, mask)
            metrics.update({k: float(v.item()) for k, v in held.items()})
        return metrics

"""Meta-Learning Training Strategy
===============================

Training strategy for Experiment 5.1: Anatomy-Agnostic Meta-Learning.
Implements the outer loop for meta-learning (e.g. MAML/Reptile style).
"""

import inspect
import logging
from collections.abc import Callable
from typing import Any, ClassVar

import torch
from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.step import compute_step_losses
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.models.capabilities import StrategyCapabilities

logger = logging.getLogger(__name__)

_RETIRED_MODEL_KEYS = (
    "meta_lr_inner",
    "inner_lr",
    "adaptation_lr",
    "inner_steps",
    "num_inner_steps",
    "adaptation_steps",
    "first_order",
)


class MetaLearningTrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Meta-Learning training strategy for anatomy-agnostic model adaptation.

    Implements outer-loop meta-learning (MAML/Reptile style) enabling models to
    quickly adapt to new anatomies or imaging parameters with minimal fine-tuning.
    \n    ## Core Philosophy

    **Objective**: Learn initial weight initialization such that few gradient steps
    on new task data yield optimal performance. Contrasts with standard supervised
    learning which optimizes for a single distribution.

    **Key Insight**: Instead of learning weights W directly, learn weights W* that
    serve as good starting points for rapid task-specific adaptation.

    ## Algorithm: MAML (Model-Agnostic Meta-Learning)

    **Outer Loop** (this strategy):
    1. Sample task i (new anatomy/contrast)
    2. **Inner Loop**: Perform k gradient steps on task i with support set
       - Compute task-specific loss: L_i(θ - α·∇L_i(θ))\n    3. **Outer Update**: Meta-gradient on query set
       - Update meta-weights: θ ← θ - β·∇L_query(θ_i')

    **Inner Loop** (task adaptation, typically offline):
    1. Load pre-trained meta-weights θ*\n    2. Compute inner-loop loss on support data
    3. Inner-loop gradient update: θ_task ← θ* - α·∇L_support
    4. Evaluate on query data with θ_task

    ## Training Process

    1. **Task Sampling**: Batch of diverse anatomies/contrasts/parameters
    2. **Inner Loop**: Few-step adaptation on support set per task
    3. **Meta Loss**: Evaluate adapted model on query set
    4. **Outer Update**: Accumulate meta-gradients across tasks
    5. **Meta Weights Update**: Aggregate task gradients

    ## Configuration

    - `training.training_mode`: 'meta_learning' or 'reconstruction'
    - Inner-loop hyperparameters (``_meta_hyperparams``) are read from
      ``training.meta_learning`` only: ``inner_lr`` (default 0.01),
      ``num_inner_steps`` (default 1) and ``first_order`` (default False).
      The outer/meta LR is the base optimizer's ``optimization.optimizer.learning_rate``.

    ## Loss Components

    - **Inner Loss**: the declared image losses on the support set
    - **Meta Loss**: the same losses on the query set

    ## Key Features

    - **Task Distribution**: Samples from diverse anatomies/parameters
    - **Few-Shot Capability**: Adapts with 5-10 support samples
    - **Gradient Stability**: Inner/outer learning rates carefully balanced
    - **Memory Efficient**: Reuses task data in query/support split
    - **Compatible**: Works with any generator architecture

    ## Advantages for MRI

    - ✅ **Cross-anatomy generalization**: Single model for brain/cardiac/knee
    - ✅ **Parameter adaptation**: Handles variant echo times, flip angles
    - ✅ **Few-shot learning**: Adapts in 5-10 batches of new anatomy
    - ✅ **Interpretable**: Tracks adaptation speed as convergence metric\n
    ## Disadvantages & Limitations

    - ❌ Expensive: Requires backward through backward (Hessian) computation
    - ❌ Slow meta-update: Cannot use large batches effectively
    - ❌ Sensitive: Requires careful tuning of inner/outer learning rates
    - ❌ Limited: Assumes smooth loss landscape for task generalization

    Attributes:
        state: TrainingState with support/query split capability
        inner_lr: Inner-loop learning rate (task-specific adaptation)
        outer_lr: Outer-loop learning rate (meta-weight update)
        device: Computation device (CUDA/CPU)

    References:
        - Finn et al. (2017): Model-Agnostic Meta-Learning for Fast Adaptation
        - Nichol et al. (2018): On First-Order Meta-Learning Algorithms
    """

    #: Loss ownership (both loops train on the declared image losses).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    folded_total_column: ClassVar[str | None] = "meta_loss"

    capabilities = StrategyCapabilities(
        paradigm="meta_learning",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )
    # functional_call on the unwrapped module bypasses DDP's all-reduce; no backend is safe.
    parallel_compat = frozenset()

    def __init__(
        self,
        env=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)

    # Meta-learning differentiates through the forward and into the total, so grad stays on
    # even when the caller is in an eval / no_grad context.
    _compute_losses_impl = torch.enable_grad()(compute_step_losses)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """Split the batch, mixed from different domains, into support and query halves."""
        input_batch, target_batch = step.input_batch, step.target_batch
        batch_size = input_batch.shape[0]
        if batch_size < 2:
            # Cannot do meta-learning with batch size 1 without explicit
            # support/query. Per CLAUDE.md #9, this is a configuration
            # error, not a fallback: silently degrading to standard
            # training would mask a misconfigured YAML and produce a
            # passes-with-warnings outcome. See
            # TODO/audit/06_strategies_specialised.md F8.
            raise ValueError(
                f"meta_learning strategy requires batch_size >= 2 to split "
                f"into support/query halves; got batch_size={batch_size}. "
                "Increase data.batch_size in the YAML."
            )

        # Split into support and query
        mid = batch_size // 2
        support_x, query_x = input_batch[:mid], input_batch[mid:]
        support_y, query_y = target_batch[:mid], target_batch[mid:]

        # A model whose forward takes an explicit sampling mask (meta_varnet) must get the real one.
        mask = read_batch_field(step.batch, "mask")
        per_row = isinstance(mask, torch.Tensor) and mask.shape[:1] == (batch_size,)
        support_m, query_m = (mask[:mid], mask[mid:]) if per_row else (mask, mask)
        model = unwrap_model(self.env.generator)
        if "mask" in inspect.signature(model.forward).parameters and mask is None:
            msg = "meta_learning: the model forward takes a sampling mask but the batch has none."
            raise ValueError(msg)
        context = {
            "support": (support_x, support_y, support_m),
            "query_mask": query_m,
            "target": query_y,
        }
        return PreparedInputs(query_x, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """The query output of the parameters adapted on the support set."""
        # Unwrapped: a DDP wrapper prefixes parameter names with ``module.``, which functional_call rejects.
        model = unwrap_model(self.env.generator)

        # MAML inner/outer loop via ``torch.func.functional_call`` against the
        # model's REAL forward signature. There is NO ``adapt_to_domain``
        # contract — grep proves no source model implements it, including the
        # ``meta_learning``-registered ``meta_varnet`` — so requiring it made
        # the whole paradigm raise TypeError and never train (2026-05-31
        # audit). Second-order by default so the query (meta) loss flows
        # gradient back to the ORIGINAL params that opt_g steps; flip
        # ``training.meta_learning.first_order=true`` for the cheaper FOMAML.
        from torch.func import functional_call

        inner_lr, inner_steps, first_order = self._meta_hyperparams()
        params: dict[str, torch.Tensor] = dict(model.named_parameters())
        # Frozen parameters are not adapted; autograd.grad refuses them.
        adaptable = [name for name, p in params.items() if p.requires_grad]

        support_x, support_y, support_m = prepared.batch_context["support"]
        needs_mask = "mask" in inspect.signature(model.forward).parameters

        def _forward(
            p: dict[str, torch.Tensor], x: torch.Tensor, m: torch.Tensor | None
        ) -> torch.Tensor:
            if needs_mask:
                out = functional_call(model, p, (x, m))
            else:
                out = functional_call(model, p, (x,))
            if isinstance(out, dict):
                out = out.get("reconstruction", next(iter(out.values())))
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out

        # --- Inner loop: SGD adaptation on the support set ---
        adapted = params
        support_loss = support_x.new_zeros(())
        inner_loss = self._inner_loss()
        for _ in range(inner_steps):
            support_loss = inner_loss(_forward(adapted, support_x, support_m), support_y)
            grads = torch.autograd.grad(
                support_loss,
                [adapted[name] for name in adaptable],
                create_graph=not first_order,
                allow_unused=True,
            )
            adapted = adapted | {
                name: adapted[name] - inner_lr * g
                for name, g in zip(adaptable, grads, strict=True)
                if g is not None
            }

        # --- Outer loop: the query set under the adapted params ---
        pred = _forward(adapted, prepared.model_input, prepared.batch_context["query_mask"])
        return Prediction(pred, intermediates=[support_loss])

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The last support loss of the adaptation, for monitoring."""
        return (Term("adaptation_loss", lambda ctx: ctx.prediction.intermediates[0], None),)

    def _inner_loss(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """The total of the declared losses, resolved once for the whole adaptation.

        Raises:
            ValueError: the arm declares none.
        """
        computer, declared = self._step_computer(())
        if not declared:
            raise ValueError(
                "meta_learning adapts and trains on the declared image losses, and none was "
                "built: add one to losses.image_losses."
            )
        iteration = resolve_loop_iteration(self)
        return lambda pred, target: computer.compute(
            pred, target, losses_dict=declared, iteration=iteration
        ).total

    def _meta_hyperparams(self) -> tuple[float, int, bool]:
        """``(inner_lr, inner_steps, first_order)`` from ``training.meta_learning`` only.

        The retired model-level spellings raise instead of being silently ignored."""
        cfg = getattr(self, "config", None) or getattr(self.env, "config", None)
        model = getattr(cfg, "model", None)
        model_kwargs = getattr(model, "model_kwargs", None)
        stale = [f"model.model_kwargs.{k}" for k in _RETIRED_MODEL_KEYS if isinstance(model_kwargs, dict) and k in model_kwargs]
        if isinstance(getattr(model, "adaptation_config", None), (dict, BaseModel)):
            stale.append("model.adaptation_config")
        if stale:
            raise ValueError(
                f"meta_learning: {', '.join(stale)} is no longer read. Declare "
                "training.meta_learning.{inner_lr, num_inner_steps, first_order} instead."
            )
        block = cfg.training.meta_learning
        if block is None:
            from spectramr.config.schemas.training.meta_learning import MetaLearningConfig

            block = MetaLearningConfig()
        return block.inner_lr, block.num_inner_steps, block.first_order

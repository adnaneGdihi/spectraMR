"""Meta-Learning Training Strategy
===============================

Training strategy for Experiment 5.1: Anatomy-Agnostic Meta-Learning.
Implements the outer loop for meta-learning (e.g. MAML/Reptile style).
"""

import inspect
import logging
from typing import Any, ClassVar

import torch
from pydantic import BaseModel

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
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


class MetaLearningTrainingStrategy(BaseTrainingStrategy):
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

    - **Inner Loss**: Task-specific L1/L2 on support set
    - **Meta Loss**: Generalization on query set (different from support)
    - **Reconstruction Loss**: Full pipeline (SSIM, perceptual, k-space)
    - **Regularization**: Optional L2 on meta-weights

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

    #: Loss ownership (the inner objective is one configured loss (l1, else mse)).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1", "l2"})
    folds_image_losses: ClassVar[bool | None] = False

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

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute meta-learning losses.

        Args:
            input_batch: Input images [B, C, H, W]
            target_batch: Target images [B, C, H, W]
            kwargs: May contain 'domain_id'

        We assume the batch is mixed from different domains or we simulate tasks.
        For simplicity in this integration, we split the batch into support and query.
        """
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

        del epoch  # meta loss is the inner objective; no epoch-warmup schedule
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

        # A model whose forward takes an explicit sampling mask (meta_varnet) must get the real one.
        mask = read_batch_field(kwargs.get("batch"), "mask")
        per_row = isinstance(mask, torch.Tensor) and mask.shape[:1] == (batch_size,)
        support_m, query_m = (mask[:mid], mask[mid:]) if per_row else (mask, mask)
        needs_mask = "mask" in inspect.signature(model.forward).parameters
        if needs_mask and mask is None:
            msg = "meta_learning: the model forward takes a sampling mask but the batch has none."
            raise ValueError(msg)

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

        # Meta-learning differentiates THROUGH the forward pass, so grad must be
        # enabled even if the caller is in an eval / no_grad context (a
        # validation pass, or grad left disabled by a prior step). Force it on.
        with torch.enable_grad():
            # --- Inner loop: SGD adaptation on the support set ---
            adapted = params
            support_loss = support_x.new_zeros(())
            for _ in range(inner_steps):
                support_loss = self._inner_loss(_forward(adapted, support_x, support_m), support_y)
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

            # --- Outer loop: meta loss on the query set with adapted params ---
            meta_loss = self._inner_loss(_forward(adapted, query_x, query_m), query_y)

        return {
            "g_total_loss": meta_loss,
            "meta_loss": meta_loss.detach(),
            "adaptation_loss": support_loss.detach(),
        }

    def _inner_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Inner/meta objective. Prefer a configured loss from ``env.losses``;
        fall back to the registry L1 (SSOT — never a hardcoded ``F.l1_loss``).
        Guards ``isinstance(dict)`` so a MagicMock ``env.losses`` (unit tests)
        falls through to the registry instead of iterating garbage."""
        losses = getattr(self.env, "losses", None)
        if isinstance(losses, dict) and losses:
            # Deterministic selection: prefer a stable, documented key rather
            # than ``next(iter(...))`` (insertion-order arbitrary). Fall back to
            # the lexicographically-first key so the inner objective is
            # reproducible across runs and dict orderings.
            for preferred in ("l1", "reconstruction", "mse", "l2"):
                if preferred in losses:
                    return losses[preferred](pred, target)
            return losses[sorted(losses)[0]](pred, target)
        from spectramr.models.losses.registry import create_loss

        return create_loss("l1")(pred, target)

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

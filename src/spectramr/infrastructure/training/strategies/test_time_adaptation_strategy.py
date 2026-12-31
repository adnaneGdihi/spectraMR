from typing import Any, ClassVar, final

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fftnc
from spectramr.infrastructure.training.backward_guard import ensure_backward_ready
from spectramr.infrastructure.training.contexts import TrainingEnvironment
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
    ObjectiveComputer,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.elementary import shared_loss


class TttAdaptationStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Test-Time Training (TTT) strategy for online model adaptation.

    Adapts model weights during inference on patient-specific data to minimize
    self-supervised objectives (e.g., data consistency). Enables dramatic performance
    improvements without retraining on new data distribution.

    ## Core Concept

    **Objective**: At inference time, perform gradient-based optimization on unlabeled
    test patient data to fine-tune model for that specific anatomy/contrast/protocol.
    Leverages unlabeled test data to adapt from training distribution.

    **Key Insight**: Test data contains information about its own expected solutions
    (via self-supervised losses like data consistency). Optimizing these signals
    effectively personalizes the model.

    ## Training Phases

    **Phase 1: Pre-training** (Offline)
    - Train model on diverse training data
    - Learn good initialization for optimization
    - Establish baseline task performance

    **Phase 2: Test-Time Adaptation** (Online/Inference)
    - Load inference test batch
    - Freeze encoder/early layers, update decoder/late layers
    - Minimize self-supervised objective (data consistency, image statistics)
    - Typically 5-10 optimization steps per test sample

    ## Self-Supervised Loss Options

    1. **Data Consistency**: Enforce measured k-space fidelity
       - L2(y, M⊙F(x)) where y=measurements, x=reconstruction
       - Physics-informed, works for undersampled data

    2. **Entropy Minimization**: Maximize model certainty
       - Encourages confident predictions on unlabeled data
       - Works for classification-style problems

    3. **Image Statistics**: Match training data distribution
       - Texture entropy, contrast range, histogram matching
       - Domain adaptation without labels

    4. **Self-Consistency**: Consistency across augmentations
       - Apply transforms (rotation, small shifts), expect predictions match
       - Enforces robustness to nuisance variations

    ## Optimization Strategy

    **Outer Loop** (training, offline):
    - Train model on labeled data
    - No TTT applied

    **Inner Loop** (test-time, online):
    1. Load test batch x_test (unlabeled)
    2. Clone model weights: θ_adapt = θ
    3. For k steps:
       - Compute self-supervised loss L_ssl(x_test, θ_adapt)
       - Backward: ∇L_ssl
       - Step: θ_adapt ← θ_adapt − α∇L_ssl
    4. Use adapted weights θ_adapt for inference on x_test
    5. Discard adapted weights before next test sample (or keep for domain consistency)

    ## Configuration

    - `training.strategy_class`: 'ttt'
    - `training.ttt.num_adaptation_steps`: Optimization iterations (5-20)
    - `training.ttt.adaptation_lr`: Step size for gradients (1e-3 to 1e-2)
    - `training.ttt.adaptation_loss`: 'data_consistency', 'entropy', 'statistics'
    - `training.ttt.frozen_modules`: Which layers to freeze ('encoder', 'all' except decoder)

    ## Loss Components

    - **Self-Supervised Loss**: Primary signal during test-time (data consistency, etc.)
    - **Reconstruction Loss**: Optional auxiliary signal if weak labels available
    - **Regularization**: Optional L2 on weight changes to stay near initialization

    ## Key Advantages

    ✅ **No Retraining**: Personalizes to new patient without new data collection
    ✅ **Works Offline**: Can be applied post-hoc during inference
    ✅ **Distribution Shift**: Handles domain shift gracefully (3T→0.05T, different protocols)
    ✅ **Interpretable**: Visualize adaptation progress via loss decrease
    ✅ **No Labels**: Uses only unlabeled test data (privacy-friendly)

    ## Disadvantages & Limitations

    ❌ **Slow Inference**: 5-20 extra optimization steps per test sample
    ❌ **Memory**: Backprop graph required during inference (GPU memory)
    ❌ **Mode Collapse**: Self-supervised losses can degrade generalization if not tuned
    ❌ **Unstable**: Adaptation can converge to poor local optima

    ## Practical Considerations

    - **Batch Size**: Test with batch_size=1 (per-sample adaptation most effective)
    - **Learning Rate**: 10-100x smaller than training LR (stability)
    - **Frozen Layers**: Typically freeze encoder (variance), train decoder only
    - **Loss Weight**: Balance self-supervised with any weak task signal
    - **Monitoring**: Track loss decrease to detect adaptation failure

    Attributes:
        state: TrainingState with model and config
        adaptation_steps: Number of optimization steps per test (default 10)
        adaptation_lr: Learning rate for TTT optimization
        adaptation_loss_fn: Self-supervised loss (data consistency, etc.)
        device: Computation device (CUDA/CPU)

    References:
        - Sun et al. (2020): Test-Time Training with Self-Supervision for Generalization
        - Cai et al. (2021): Exploiting Unlabeled Data in Self-Training with Confidence-Amplified Consistency Regularization
    """

    #: Loss ownership (the objective is the inline consistency term).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    capabilities = StrategyCapabilities(
        paradigm="ttt",
        lifecycle_stage=LifecycleStage.ADAPT,
        required_witnesses=("adapt_stage_declares_parent",),
    )
    prepares_model_input: ClassVar[bool] = False

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    def _setup_strategy_specific_components(self) -> None:
        # Get TTT parameters from config
        # Check if adaptation config exists (for meta-learning strategies)
        # Canonical home is the typed training.ttt block (TTT and meta-learning
        # are distinct paradigms; reading ttt from model.adaptation_config
        # conflated them). Fall back to the legacy adaptation_config for
        # backward compatibility, else raise (pitfall #15).
        ttt = getattr(self.config.training, "ttt", None)
        if ttt is not None:
            self.num_adaptation_steps = ttt.adaptation_steps
            self.adaptation_lr = ttt.adaptation_lr
            self.consistency_weight = ttt.consistency_weight
        elif hasattr(self.config.training, "adaptation_config"):
            adaptation_config = self.config.training.adaptation_config
            self.num_adaptation_steps = adaptation_config.adaptation_steps
            self.adaptation_lr = adaptation_config.adaptation_lr
            # consistency_weight is not in meta-learning config, use default
            self.consistency_weight = 1.0
        else:
            raise ConfigurationError(
                "Test-time adaptation requires adaptation configuration. "
                "Configure the typed training.ttt block (adaptation_steps / "
                "adaptation_lr / consistency_weight) in your YAML file."
            )

        # We might need a separate optimizer for TTT if we don't want to affect global state
        # But BaseTrainingStrategy uses self.state.opt_g
        # We'll use the existing optimizer but maybe we should reset it or use a new one?
        # For simplicity, we use the provided optimizer.
        pass

    @final
    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Optimized training step for TTT using closures.

        Performs the inner loop adaptation as a single optimization step config.
        """
        if input_batch is None or target_batch is None:
            input_batch, target_batch = self._unpack_batch(batch)

        def ttt_closure() -> torch.Tensor:
            """Run the N-1 inner adaptation steps, then return the final loss."""
            for step in range(self.num_adaptation_steps - 1):
                self.env.opt_g.zero_grad(set_to_none=True)

                # Forward pass and loss
                losses = self._compute_losses_impl(
                    input_batch, target_batch, epoch, step=step, batch=batch, **kwargs
                )
                loss = losses["g_total_loss"]

                # These N-1 backwards bypass ``StepExecutor``, so its graph check is
                # called here (#1952).
                ensure_backward_ready(loss, name="ttt_adaptation_inner", global_step=step)
                loss.backward()
                self.env.opt_g.step()

            # Final step: Compute loss and return for Trainer to handle backward/step
            self.env.opt_g.zero_grad(set_to_none=True)
            # #1190: bypasses the ``_compute_losses`` wrapper, so arm the
            # ``model_output`` snapshot here. FINAL call only -- the inner-loop
            # calls are pre-adaptation states (see ``_capture_model_output``).
            with self._capture_model_output(
                module=self.env.generator,
                input_batch=input_batch,
                target_batch=target_batch,
                step=int(kwargs.get("iteration", 0) or 0),
                batch=batch,
            ):
                final_losses = self._compute_losses_impl(
                    input_batch,
                    target_batch,
                    epoch,
                    step=self.num_adaptation_steps - 1,
                    batch=batch,
                    **kwargs,
                )
            final_loss = final_losses["g_total_loss"]

            # Store final metrics
            self._last_step_metrics = {
                k: v.detach() if isinstance(v, torch.Tensor) else v
                for k, v in final_losses.items()
            }
            return final_loss

        return [
            {
                "name": "ttt_adaptation",
                "closure": ttt_closure,
                "optimizer": self.env.opt_g,
                "model": self.env.generator,
            }
        ]

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = step.batch
        mask = read_batch_field(batch, "mask")
        measured = read_batch_field(batch, "measured_kspace")
        missing = [n for n, v in (("mask", mask), ("measured_kspace", measured)) if v is None]
        if missing:
            raise ValueError(
                f"test_time_adaptation grades data consistency and needs {' and '.join(missing)} "
                "on the batch, and this batch carries none."
            )
        return PreparedInputs(step.input_batch, batch_context={"mask": mask, "measured": measured})

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        """Data consistency: the prediction's k-space against the measured k-space."""
        reconstructed = prediction.output
        mask = prepared.batch_context["mask"].to(reconstructed.device)
        measured = prepared.batch_context["measured"].to(reconstructed.device)
        predicted = fftnc(reconstructed, dims=(-2, -1))
        return LossInputs(pred=predicted, target=measured, kwargs={"mask": mask})

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    def _step_computer(self, terms: tuple[LossTerm, ...]) -> tuple[Any, dict[str, Any]]:
        return ObjectiveComputer(self, self._consistency_loss), {}

    def _consistency_loss(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, **_: Any
    ) -> LossOutput:
        # Squared, so a soft mask weighs the residual as ``|r * mask|^2`` does.
        weight = mask.to(pred.real.dtype).square()
        dc_loss = shared_loss("masked_kspace_l2")(pred, target, weight)
        # The objective is the summed energy: the registered mean times its total weight.
        entries = 2.0 * weight.expand_as(pred).sum()
        total = self.consistency_weight * entries * dc_loss
        return LossOutput(total=total, components={"dc_loss": dc_loss})

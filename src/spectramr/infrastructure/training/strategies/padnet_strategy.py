"""PaDNet Training Strategy
========================

Training strategy for Physics-Informed Generative Latent Volume (PaDNet).
Implements the physics-driven loop:
1. Encode condition (T1w)
2. Generate latent q-maps (Diffusion/Generator)
3. Decode via Bloch Simulator
4. Compute loss on final image
"""

from dataclasses import replace
from functools import partial
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.distributed.owned_modules import OWNED_CALL
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    DeclaredLossComputer,
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    ObjectiveComputer,
)
from spectramr.infrastructure.training.strategies.padnet_step import (
    bloch_image,
    magnitude_target,
    physics_objective,
)
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.static_weight import static_loss_weight


class PaDNetTrainingStrategy(InlineObjectiveMixin, DiffusionTrainingStrategy):
    """Training strategy for PaDNet: Physics-Driven Parameter Mapping Network.

    Trains latent diffusion models to generate MRI tissue property maps (T1, T2, T2*)
    from single images or multi-contrast acquisitions. Integrates physics-informed
    loss to ensure generated parameters are physiologically plausible.\n    ## Architecture Overview

    **Pipeline**:
    1. Condition: Input T1-weighted image (or multi-contrast image)
    2. Latent Diffusion: Generate latent q-maps via diffusion model
    3. Decoder: Convert latent codes to parameter maps (T1, T2, T2*)
    4. Forward Model: Run Bloch simulator with generated parameters
    5. Reconstruction: Compare simulated contrast to acquisition
    6. Physics Loss: Enforce tissue parameter ranges, expected statistics

    ## Unique Aspects vs Standard Diffusion

    **Physics-Informed Generation**:
    - Generated T1/T2 values must match expected tissue ranges
    - Brain: T1=500-2000ms, T2=20-100ms
    - Cardiac: T1=200-2000ms, T2=20-200ms
    - Parameters constrained via physics loss not just L1

    **Quantitative MRI Constraint**:
    - Generated maps should produce realistic signal evolution
    - Bloch simulator validates parameter quality
    - Enforces consistency with acquisition physics

    **Multi-Modality Integration**:
    - Ingests any contrast image as condition
    - Learns to synthesize tissue parameters
    - Enables quantitative reconstruction from arbitrary contrast

    ## Training Process

    1. **Condition Encoding**: T1-weighted → Encoder → Condition embedding
    2. **Diffusion Sampling**: t=T→0 diffusion with condition guidance
    3. **Latent Decoding**: Decode latent codes → T1/T2/T2* maps
    4. **Physics Validation**: Bloch simulate parametrized tissue → synthetic signal
    5. **Loss Computation**:
       - Image-domain L1 (synthetic vs ground truth)
       - Physics loss (parameter bounds, statistics)
       - Diffusion loss (score matching, denoising)
    6. **Backward**: Update encoder, decoder, diffusion model jointly

    ## Configuration

    - `training.training_mode`: Must be 'padnet' or 'diffusion'
    - `training.diffusion.timesteps`: Diffusion steps (1000 typical)
    - `training.padnet.param_types`: ['T1', 'T2', 'T2*'] to generate
    - `training.padnet.physics_loss_weight`: λ_physics (0.1-1.0)
    - `physics.bloch.enabled`: Must be true for Bloch simulator

    ## Loss Components

    1. **Diffusion Loss**: Score-based denoising (primary for latent)
       - Predict noise at each timestep
       - MSE between predicted and actual noise

    2. **Reconstruction Loss**: Synthetic image vs. acquisition
       - L1 or L2 on simulated MRI signal
       - Enforces consistency with measurement

    3. **Physics Loss**: Parameter physiological constraints
       - Bounds violations: penalty for T1 < 100 or T1 > 4000
       - Distribution match: KL between generated and literature T1/T2
       - Smoothness: spatial consistency of parameter maps

    4. **Adversarial Loss**: Optional discriminator on parameter maps
       - Fools discriminator to generate realistic maps
       - Helps with texture/spatial plausibility

    ## Key Features

    ✅ **Quantitative**: Generates interpretable tissue parameters (not just images)
    ✅ **Physical**: Integrated Bloch simulator validates outputs
    ✅ **Unconstrained**: Works from any input contrast via conditioning
    ✅ **Interpretable**: Generated parameters have clinical meaning
    ✅ **Differentiable**: End-to-end learning enabled by differentiable physics

    ## Inference

    1. Load condition image (e.g., T1-weighted)
    2. Run diffusion model with condition guidance
    3. Decode latent codes → parameter maps
    4. Optional: Simulate signal with Bloch model for verification
    5. Output: T1, T2, T2* tissue parameter maps

    ## Advantages

    - **Quantitative Reconstruction**: Directly generate tissue parameters
    - **Physics-Enforced**: Bloch simulator ensures physical validity
    - **Synthesis**: Can synthesize parametrized tissue even without paired data
    - **Multi-Site**: Parameters are site/scanner-independent

    ## Disadvantages

    - **Complexity**: Requires Bloch simulator (computational cost)
    - **Slow**: Forward Bloch simulation per batch expensive
    - **Data Need**: Requires good ground truth parameter maps for training
    - **Calibration**: Parameter-to-signal mapping needs fine-tuning

    Attributes:
        state: TrainingState with PaDNet models and config
        loss_computer: UnifiedDiffusionLossComputer for multi-term loss
        physics_loss: PhysicsInformedLoss for parameter validation
        bloch_simulator: Differentiable Bloch equation simulator
        device: Computation device (CUDA/CPU)

    References:
        - Cohen et al. (2021): MRI Parameter Mapping with Accelerated Pocket Dictionaries
        - Knoll et al. (2020): Physics-Based Deep Learning
    """

    capabilities = replace(DiffusionTrainingStrategy.capabilities, paradigm="padnet")

    #: Loss ownership (issue #1918). The physics loss module returns l2_image, an image-space L2 against the
    #: target -- declared inline so the fold does not count it twice. Nothing
    #: else from losses.image_losses reaches the objective: the hook returns the
    #: physics module's dict and never calls super() or the fold.
    inline_losses: ClassVar[frozenset[str]] = frozenset({"l2"})
    folds_image_losses: ClassVar[bool] = False

    # parallel_compat: Every training step calls generator.predict_q_maps, outside the wrapped
    # forward, which the call declaration refuses under ddp; the parent's permission is not
    # inherited.
    parallel_compat = frozenset({"replicated"})

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        own = (("generator.predict_q_maps", OWNED_CALL),)
        return (*super().owned_module_declarations(config), *own)

    def __init__(
        self,
        env=None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)

        # Initialize Physics Loss — SSOT: the loss-weight table
        self.physics_loss = create_loss(
            "physics_informed",
            lambda_l2=static_loss_weight(self._weight_table, "lambda_padnet_l2"),
            lambda_dc=static_loss_weight(self._weight_table, "lambda_padnet_dc"),
            lambda_reg=static_loss_weight(self._weight_table, "lambda_padnet_reg"),
        )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        return ObjectiveComputer(self, partial(physics_objective, self.physics_loss)), {}

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The condition image and the target's sequence parameters from the batch."""
        input_batch = step.input_batch
        # 1. Get Sequence Parameters for the TARGET image
        # The dataset should provide these metadata fields.
        batch = step.batch

        _missing = object()

        # Helper to extract metadata regardless of batch type (dict or TrainingBatch)
        def get_meta(key):
            """Extract a metadata field, returning a missing-sentinel when absent.

            Args:
                key (str): Metadata key to look up (e.g. ``"tr"`` / ``"te"``).
            Returns:
                Any: The metadata value, or ``_missing`` if the key is absent.
            """
            if isinstance(batch, dict):
                return batch.get(key, _missing)
            return getattr(batch, "metadata", {}).get(key, _missing)

        # Sequence params are a required physics input — never fabricate TR/TE.
        # A Bloch solver run against hardcoded defaults trains the physics loss
        # against a fiction (pitfall #1/#15), so refuse to proceed when absent.
        tr = get_meta("tr")
        te = get_meta("te")
        if tr is _missing or te is _missing:
            raise ValueError(
                "PaDNet physics loss requires 'tr'/'te' in batch metadata; "
                "refusing to fabricate sequence params."
            )

        # Ensure params are tensors [B]
        batch_size = input_batch.size(0)
        if isinstance(tr, (float, int)):
            tr = torch.full((batch_size,), float(tr), device=input_batch.device)
        if isinstance(te, (float, int)):
            te = torch.full((batch_size,), float(te), device=input_batch.device)

        return PreparedInputs(
            input_batch, batch_context={"tr": tr, "te": te, "target": step.target_batch}
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """q-maps from one forward, decoded to a magnitude image by the Bloch solver."""
        condition = prepared.model_input
        tr, te = prepared.batch_context["tr"], prepared.batch_context["te"]

        # 2. One-shot q-maps: no ground-truth maps exist, so only the Bloch loss trains them.
        generator = self.inner_for_call(self.env.generator, "generator.predict_q_maps")
        if hasattr(generator, "predict_q_maps"):
            q_maps = generator.predict_q_maps(condition)
        else:
            raise NotImplementedError("PaDNet must implement predict_q_maps for this strategy.")

        return Prediction(bloch_image(self.env.generator, q_maps, condition, tr, te))

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return LossInputs(
            pred=prediction.output, target=magnitude_target(prepared.batch_context["target"])
        )

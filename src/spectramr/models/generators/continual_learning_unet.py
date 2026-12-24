import torch
import torch.nn as nn

from spectramr.data.precision import require_device_lift_route
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.losses.anchored_l2 import AnchoredL2Penalty
from spectramr.models.reconstruction.unet import StandardUNetGenerator
from spectramr.models.registry import register_model

__all__ = ["ContinualLearningUNet"]


@register_model(name="continual_learning_unet", training_mode="reconstruction")
class ContinualLearningUNet(nn.Module, IGenerator):
    """
    Continual Learning U-Net with Elastic Weight Consolidation (EWC) support (Experiment 108).

    Wraps a standard U-Net and adds methods to store Fisher Information Matrix
    and previous parameters for EWC loss calculation.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        self.generator = StandardUNetGenerator(in_channels=in_channels, out_channels=out_channels)

        # EWC storage
        self.register_buffer("ewc_lambda", torch.tensor(0.0))  # Strength of EWC
        self.fisher = {}  # Fisher Information Matrix (diagonal)
        self._penalty: AnchoredL2Penalty | None = None  # owns the previous-task anchor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(x)

    def store_fisher_and_params(self, dataloader, device, num_samples=100):
        """
        Compute and store Fisher Information Matrix and current parameters.
        Call this after finishing a task.
        """
        self.eval()
        fisher = {
            n: torch.zeros_like(p) for n, p in self.generator.named_parameters() if p.requires_grad
        }

        # 1. Compute Fisher (diagonal approximation)
        # F_i = E [ (grad_i log p(x))^2 ]
        # We approximate by accumulating squared gradients of the loss
        require_device_lift_route("continual-learning Fisher estimation")
        count = 0
        for batch in dataloader:
            if count >= num_samples:
                break

            inputs, targets = batch
            inputs, targets = inputs.to(device), targets.to(device)

            self.zero_grad()
            outputs = self(inputs)
            loss = nn.MSELoss()(outputs, targets)  # Use task loss
            loss.backward()

            for n, p in self.generator.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.data**2

            count += inputs.shape[0]

        # Normalize
        for n in fisher:
            fisher[n] /= count
            self.fisher[n] = fisher[n]

        # 2. Anchor the penalty at the current parameters
        self._penalty = AnchoredL2Penalty("fisher", 1.0)
        self._penalty.bind(self.generator, self.fisher)

    def ewc_loss(self):
        """EWC penalty (ewc_lambda / 2) * sum_i F_i (theta_i - theta_old_i)^2, differentiable."""
        if self._penalty is None:
            raise RuntimeError(
                "ewc_loss requested but no Fisher exists; call store_fisher_and_params after a task"
            )
        return self.ewc_lambda * self._penalty(model=self.generator)

    def get_parameter_count(self) -> int:
        return self.generator.get_parameter_count()

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.generator.get_output_shape(input_shape)

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    @property
    def name(self) -> str:
        return "continual_learning_unet"

import torch
import torch.nn as nn


class NoiseInjection(nn.Module):
    """
    Noise injection layer that adds Gaussian noise to the input with a given probability.
    """

    def __init__(self, p: float = 0.0, alpha: float = 0.05):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.p > 0:
            mask = (torch.rand_like(x) < self.p).float()
            noise = torch.randn_like(x) * self.alpha
            return x + mask * noise
        return x

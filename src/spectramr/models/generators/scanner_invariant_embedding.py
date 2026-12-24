"""Scanner-Invariant Embedding Generator

Learns domain-invariant representations across different MRI scanners using
adversarial training and domain adaptation techniques.
"""

import torch
import torch.nn as nn

from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["DomainDiscriminator", "ScannerInvariantEmbedding"]


class DomainDiscriminator(nn.Module):
    """Discriminator that predicts scanner/domain from features."""

    def __init__(self, feature_dim: int = 256, num_domains: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_domains),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global average pooling if input is spatial
        if x.dim() == 4:
            x = torch.mean(x, dim=[2, 3])
        return self.network(x)


@register_model(name="scanner_invariant_embedding", training_mode="domain_adaptation")
class ScannerInvariantEmbedding(nn.Module, IGenerator):
    """Generator with scanner-invariant feature learning.

    Uses adversarial domain adaptation to learn representations that are
    invariant to scanner manufacturer, field strength, and protocol differences.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_features: int = 64,
        embedding_dim: int = 256,
        num_domains: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.embedding_dim = embedding_dim

        # Encoder: Extract scanner-invariant features
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_features, 3, 1, 1),
            nn.BatchNorm2d(base_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features, base_features * 2, 3, 2, 1),
            nn.BatchNorm2d(base_features * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features * 2, base_features * 4, 3, 2, 1),
            nn.BatchNorm2d(base_features * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features * 4, embedding_dim, 3, 1, 1),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True),
        )

        # Domain discriminator (for adversarial training)
        self.domain_discriminator = DomainDiscriminator(embedding_dim, num_domains)

        # Decoder: Reconstruct from invariant features
        self.decoder = nn.Sequential(
            nn.Conv2d(embedding_dim, base_features * 4, 3, 1, 1),
            nn.BatchNorm2d(base_features * 4),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_features * 4, base_features * 2, 3, 1, 1),
            nn.BatchNorm2d(base_features * 2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_features * 2, base_features, 3, 1, 1),
            nn.BatchNorm2d(base_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_features, out_channels, 3, 1, 1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract scanner-invariant features."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct from features."""
        return self.decoder(z)

    def predict_domain(self, features: torch.Tensor) -> torch.Tensor:
        """Predict domain/scanner from features (for adversarial loss)."""
        return self.domain_discriminator(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode then decode."""
        z = self.encode(x)
        return self.decode(z)

    def generate(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate samples - for ScannerInvariantEmbedding, z is the input state."""
        return self.forward(z)

    @property
    def name(self) -> str:
        return "scanner_invariant_embedding"

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

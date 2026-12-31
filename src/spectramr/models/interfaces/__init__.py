"""Model Interfaces Package
=======================

This package exposes the contracts that concrete model implementations follow.
The interfaces reinforce SOLID principles by encouraging loose coupling and
high cohesion across the codebase.
"""

from .latent_access import LatentAccessMixin, SupportsLatentAccess
from .models import IDiscriminator, IGenerator, IModel

__all__ = [
    "IDiscriminator",
    "IGenerator",
    "IModel",
    "LatentAccessMixin",
    "SupportsLatentAccess",
]

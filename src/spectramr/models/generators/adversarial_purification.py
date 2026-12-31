from collections.abc import Mapping
from typing import Any, ClassVar

import torch
import torch.nn as nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["AdversarialPurificationDiffusion"]

_DEFAULT_BASE = ChildNode(type="conditional_diffusion_generator")


@register_model(name="adversarial_purification", training_mode="diffusion")
class AdversarialPurificationDiffusion(nn.Module, IGenerator):
    """
    Adversarial Purification using Diffusion Models (Experiment 106).

    This model wraps a pre-trained diffusion model.
    It implements the purification process:
    1. Add noise to the input image (diffuse) up to timestep t*.
    2. Denoise from t* back to 0.

    This removes adversarial perturbations which are usually high-frequency and fragile.
    """

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {"base": ChildSlot(swept=False)}

    def __init__(
        self,
        base: ChildNode | Mapping[str, Any] = _DEFAULT_BASE,
        purification_timestep: int = 100,  # t*
    ):
        """
        Args:
            base: ``{type, params}`` of the diffusion model that purifies.
        """
        super().__init__()
        self.diffusion = build_child(AdversarialPurificationDiffusion, "base", base)
        self.purification_timestep = purification_timestep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Adversarially perturbed image [B, C, H, W]
        Returns:
            Purified image"""
        # 1. Diffuse (Add noise)
        t = torch.tensor([self.purification_timestep], device=x.device).repeat(x.shape[0])
        noise = torch.randn_like(x)

        # q_sample gets x_t from x_0
        x_t = self.diffusion.q_sample(x, t, noise)

        # 2. Denoise (Reverse process)
        # We need to run p_sample loop from t down to 0
        current_x = x_t

        for i in reversed(range(self.purification_timestep + 1)):
            t_step = torch.tensor([i], device=x.device).repeat(x.shape[0])
            current_x = self.diffusion.p_sample(current_x, t_step)

        return current_x

    def get_parameter_count(self) -> int:
        return self.diffusion.get_parameter_count()

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    @property
    def name(self) -> str:
        return "adversarial_purification"

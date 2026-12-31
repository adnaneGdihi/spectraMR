"""Latent-diffusion generator with a pixel-space high-frequency residual head.

Latent diffusion compresses the image into a small latent before running
the reverse process. That compression is cheap and gives easier
conditioning, but it discards high-frequency content -- small lesions
and fine textures lose sharpness after the autoencoder round-trip.

This wrapper restores the missing detail with a *small* pixel-space
UNet residual head that takes the decoded image (plus an optional
contrast-conditioning embedding) and predicts a residual added back to
the decoded output:

.. math::

    \\hat{x}_0 = D\\bigl((z_t - \\sqrt{1-\\bar\\alpha_t}\\,\\hat\\epsilon)/\\sqrt{\\bar\\alpha_t}\\bigr),
    \\qquad \\hat{x}_{\\text{final}} = \\hat{x}_0 + h_\\theta(\\hat{x}_0, c_{\\text{contrast}})

The backbone predicts the latent noise :math:`\\hat\\epsilon` from :math:`z_t`; the
image terms score :math:`\\hat{x}_{\\text{final}}` against the image target.

The head is trained against the high-frequency component of the target
(``target - lowpass(target)``) via the registered
``high_frequency_residual`` loss, so it learns to recover detail rather
than copy the target.

Multi-contrast Item 2 (``TODO/backlog_multi_contrast_remaining.md``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.generators.latent_diffusion_residual_head_unet import _ResidualHeadUNet
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

_DEFAULT_BACKBONE = ChildNode(type="latent_diffusion")


@register_model(
    name="latent_diffusion_residual_head",
    training_mode="diffusion",
    supports_contrast_conditioning=True,
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=True,
)
class LatentDiffusionWithResidualHead(nn.Module, IGenerator):
    """Latent-diffusion backbone composed with a pixel-space residual head.

    The backbone is the existing ``latent_gan_generator`` registered as
    :class:`LatentDiffusionGenerator`. The residual head receives the
    decoded image (and an optional contrast embedding) and predicts a
    high-frequency residual that is added back to the decoded output.

    Args:
        backbone: ``{type: latent_diffusion, params}``, built as the
            :class:`LatentDiffusionGenerator`; its channels and ``num_contrasts``
            default to this model's.
        residual_head: Mapping of kwargs for the residual UNet
            (``base_channels``, ``depth``, ``contrast_conditioning``).
        in_channels: Image input channels (default 1).
        out_channels: Image output channels (default 1).
        num_contrasts: Number of distinct contrasts for the conditioning
            embedding when ``residual_head.contrast_conditioning`` is True.
    """

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "backbone": ChildSlot(
            defaulted=frozenset({"in_channels", "out_channels", "num_contrasts"}),
            types=frozenset({"latent_diffusion"}),
            swept=False,
        ),
    }

    def __init__(
        self,
        backbone: ChildNode | Mapping[str, Any] = _DEFAULT_BACKBONE,
        residual_head: dict[str, Any] | None = None,
        in_channels: int = 1,
        out_channels: int = 1,
        num_contrasts: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.backbone = build_child(
            LatentDiffusionWithResidualHead,
            "backbone",
            backbone,
            defaults={
                "in_channels": in_channels,
                "out_channels": out_channels,
                "num_contrasts": num_contrasts,
            },
        )

        rh_cfg = dict(residual_head or {})
        use_contrast = bool(rh_cfg.pop("contrast_conditioning", False))
        contrast_dim = num_contrasts if use_contrast else 0
        self.residual_head = _ResidualHeadUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=int(rh_cfg.get("base_channels", 32)),
            depth=int(rh_cfg.get("depth", 3)),
            contrast_dim=contrast_dim,
        )
        if use_contrast:
            self.contrast_embedding = nn.Embedding(num_contrasts, num_contrasts)
        else:
            self.contrast_embedding = None

    # The latent-diffusion protocol the strategy, validation and predict call is the
    # backbone's; the head only acts on decoded images.
    @property
    def config(self) -> Any:
        return self.backbone.config

    @property
    def diffusion(self) -> Any:
        return self.backbone.diffusion

    def set_diffusion_schedule(self, **kwargs: Any) -> None:
        self.backbone.set_diffusion_schedule(**kwargs)

    def load_autoencoder_state(self, state: Any, *, freeze: bool, source: str) -> None:
        self.backbone.load_autoencoder_state(state, freeze=freeze, source=source)

    def encode_to_latent(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode_to_latent(x)

    def decode_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.backbone.decode_from_latent(z)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: dict | None = None,
        condition_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Latent noise prediction: ``z_t -> eps_hat``, both ``[B, latent_channels, h, w]``.

        The head never sees this tensor. The strategy forms the latent x0 estimate from
        ``eps_hat`` and calls :meth:`decode_and_refine`.
        """
        return self.backbone(
            x, timesteps=timesteps, context=context, condition_image=condition_image
        )

    def refine(self, decoded: torch.Tensor, contrast_idx: torch.Tensor | None) -> torch.Tensor:
        """``decoded + h(decoded, c)`` in image space."""
        embed = None
        if self.contrast_embedding is not None:
            if contrast_idx is None:
                raise ValueError(
                    "residual_head.contrast_conditioning is true but contrast_idx is None: "
                    "the head would run contrast-agnostic. Enable data.multi_contrast so the "
                    "batch carries contrast_idx, or turn contrast_conditioning off."
                )
            embed = self.contrast_embedding(contrast_idx.long())
        if decoded.shape[1] != self.residual_head.encoders[0][0].in_channels:
            raise ValueError(
                f"residual head expects an image with "
                f"{self.residual_head.encoders[0][0].in_channels} channel(s), got "
                f"{tuple(decoded.shape)}; it must be fed the decoded image, not a latent."
            )
        return decoded + self.residual_head(decoded, embed)

    def decode_and_refine(
        self, latent_x0: torch.Tensor, contrast_idx: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode the latent x0 estimate and add the image-space residual (#1066)."""
        return self.refine(self.decode_from_latent(latent_x0), contrast_idx)

    def sample(
        self,
        shape: tuple[int, ...],
        device: str = "cpu",
        contrast_idx: torch.Tensor | None = None,
        condition_image: torch.Tensor | None = None,
        num_inference_steps: int | None = None,
    ) -> torch.Tensor:
        """Reverse-sample with the backbone, then refine the decoded image."""
        decoded = self.backbone.sample(
            shape,
            device=device,
            contrast_idx=contrast_idx,
            condition_image=condition_image,
            num_inference_steps=num_inference_steps,
        )
        return self.refine(decoded, contrast_idx)

    def residual_head_param_ratio(self) -> float:
        """Return ``|head| / |backbone|``.

        Used by the acceptance test in
        ``tests/unit/generators/test_latent_diffusion_with_residual_head.py``
        to verify the head stays lightweight (< 10 % of backbone params).
        """
        head_params = sum(p.numel() for p in self.residual_head.parameters())
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        if backbone_params == 0:
            return float("inf")
        return head_params / backbone_params


__all__ = ["LatentDiffusionWithResidualHead"]

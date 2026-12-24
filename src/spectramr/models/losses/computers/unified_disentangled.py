"""Unified Disentangled Loss Computer - SSOT Implementation.

Computes all disentanglement-related losses in standardized LossOutput format.
Supports self-reconstruction, style/content consistency, pinning/bloch prior,
and multi-scale perceptual/structural losses.
"""

import logging
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.config.schemas.enums import SignalDomain
from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.computers.base import (
    DEFAULT_LOSS_DEVICE,
    BaseLossComputer,
    LossOutput,
)
from spectramr.models.losses.weights import canonical_loss_name

logger = logging.getLogger(__name__)


KNOWN_LOSS_COMPONENTS = [
    "recon",
    "recon_a",
    "recon_b",
    "recon_ba",
    "l1",
    "l2",
    "style_consistency",
    "content_consistency",
    "bloch_regression",
    "kl",
    "mind_ssc",
    "ssim",
    "ms_ssim",
    "perceptual",
    "hfen",
    "ffl",
    "hist",
    "tv_bias_field",
    "tv",
    "explicit_gradient",
    "patch_nce",
]

#: Component key -> the loss name its weight is declared under in the shared table. The
#: reconstruction term is stacked under ``losses.reconstruction.loss_type`` itself.
_WEIGHT_NAMES = {
    "recon_b": "recon",
    "recon_ba": "recon",
    "style_consistency": "style",
    "bloch_regression": "bloch",
    "patch_nce": "cut_patch_nce",
}

#: Built losses scored on ``(pred, target)`` for a config without declarative lists.
_LEGACY_STRUCTURAL = (
    "ssim",
    "ms_ssim",
    "perceptual",
    "mind_ssc",
    "hfen",
    "ffl",
    "explicit_gradient",
    "hist",
)


def _patch_nce(real: torch.Tensor, fake: torch.Tensor, tau: float, max_patches: int = 256):
    """Mean over the batch of the InfoNCE between matching rows of ``fake`` and ``real``.

    ``real``/``fake`` are ``[B, P, C]`` and L2-normalised. Past ``max_patches`` each batch
    element draws its own random subset (a full ``[P, P]`` logits matrix would OOM), in one
    batched draw instead of a ``randperm`` and a ``bmm`` per element.
    """
    b, num_patches, _ = real.shape
    if num_patches > max_patches:
        idx = torch.rand(b, num_patches, device=real.device).topk(max_patches, dim=1).indices
        real = real.gather(1, idx.unsqueeze(-1).expand(-1, -1, real.shape[-1]))
        fake = fake.gather(1, idx.unsqueeze(-1).expand(-1, -1, fake.shape[-1]))
    logits = torch.bmm(fake, real.transpose(1, 2)) / tau  # [B, N, N]
    n = logits.shape[-1]
    labels = torch.arange(n, device=logits.device).expand(b, n)
    return F.cross_entropy(logits.reshape(b * n, n), labels.reshape(-1))


class UnifiedDisentangledLossComputer(BaseLossComputer):
    """Unified Disentangled loss computer implementing SSOT pattern.

    Handles the complex loss landscape of Disentangled Representation Learning (DRL).
    """

    def __init__(
        self,
        config: Any,
        device: torch.device = DEFAULT_LOSS_DEVICE,
        losses: Mapping[str, nn.Module | None] | None = None,
    ):
        """
        Args:
            losses: The director's loss modules (``env.losses``); required with a config.
        """
        super().__init__(config, device, losses)
        # Unused (no schema field enables uncertainty weighting); kept for checkpoint state.
        self.log_vars = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros(1, dtype=torch.float32, device=device))
                for name in KNOWN_LOSS_COMPONENTS
            }
        )

    def _initialize_losses(self) -> None:
        """Take the director's loss modules; no config is the test fallback."""
        if self.config is not None:
            self.losses = self._director_losses()
            self._declared_recon_loss()
            unscored = [
                f"{list_name}[{entry.name}]"
                for list_name, domain in LOSS_LIST_DOMAINS.items()
                if domain in (SignalDomain.KSPACE, SignalDomain.COMPLEX_IMAGE)
                for entry in getattr(self.config.losses, list_name, None) or ()
                if entry.enabled and entry.weight > 0
            ]
            if unscored:
                raise ConfigurationError(
                    f"The disentangled loss computer scores image-domain terms only; "
                    f"losses.{unscored} would not be trained. Declare them under image_losses."
                )
            return

        # No config supplied (direct construction in a test/script) — the ONLY
        # sanctioned minimal fallback.
        self.losses = {
            "l1": nn.L1Loss(),
            "mse": nn.MSELoss(),
            "kl": nn.KLDivLoss(reduction="batchmean"),
        }

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute all disentanglement losses, each weighted once by the shared table."""
        loss_type = self.config.losses.reconstruction.loss_type
        recon = self._compute_recon_losses(pred, target, **kwargs)

        # 1. The declared reconstruction loss, stacked under its own name (one weight).
        components: dict[str, torch.Tensor] = {loss_type: recon.pop("recon_a")}
        components.update(recon)

        # 2. Style/Content Latent Consistency & PatchNCE
        components.update(self._compute_latent_losses(**kwargs))

        # 3. Physics/Bloch Prior
        components.update(self._compute_physics_losses(**kwargs))

        # 4. Structural/Perceptual Losses
        components.update(self._compute_structural_losses(pred, target, **kwargs))

        # 5. KL Divergence (Controlled Capacity)
        components.update(self._compute_kl_losses(iteration=iteration, **kwargs))

        weights = {
            key: self._get_loss_weight(_WEIGHT_NAMES.get(key, key), epoch, iteration=iteration)
            for key in components
        }
        total = self._stack_components(components, weights, epoch=epoch, iteration=iteration)

        # Logged under the historical keys too, after stacking, so never summed twice.
        components["recon_a"] = components["recon"] = components[loss_type]

        # Detached tensors, not ``.item()``: one device sync per component per
        # step for a dict no training-path caller reads.
        metrics: dict[str, float | torch.Tensor] = {
            k: v.detach() if isinstance(v, torch.Tensor) else float(v)
            for k, v in components.items()
        }

        return LossOutput(total=total, components=components, metrics=metrics)

    def _declared_recon_loss(self) -> nn.Module:
        """The declared reconstruction loss, never a bare L1 built here (#2016).

        That L1 trained every disentangled arm at weight 10.0 while their declared
        loss sat unused. Checked at construction too, so audit and smoke see it.
        """
        recon_type = getattr(self.config.losses.reconstruction, "loss_type", "l1")
        loss_fn = self.losses.get(recon_type)
        if loss_fn is None:
            raise ValueError(
                f"losses.reconstruction.loss_type={recon_type!r} is not among the built "
                f"losses {sorted(self.losses)}; declare it under losses.image_losses (#2016)."
            )
        return loss_fn

    def _compute_recon_losses(
        self, pred: torch.Tensor, target: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Compute L1/L2 reconstruction losses."""
        l1_fn = self._declared_recon_loss()
        recon_components: dict[str, torch.Tensor] = {}

        recon_a = l1_fn(pred, target)
        recon_components["recon_a"] = recon_a

        if kwargs.get("is_paired"):
            x_ab = kwargs.get("x_ab")
            x_b = kwargs.get("x_b")
            if x_ab is not None and x_b is not None:
                recon_b = l1_fn(x_ab, x_b)
                recon_components["recon_b"] = recon_b

            x_ba = kwargs.get("x_ba")
            x_a = kwargs.get("x_a")
            if x_ba is not None and x_a is not None:
                recon_ba = l1_fn(x_ba, x_a)
                recon_components["recon_ba"] = recon_ba

        return recon_components

    @staticmethod
    def _align_spatial(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Bilinearly interpolate pred to match target spatial dims if needed."""
        if pred.shape == target.shape:
            return pred
        if pred.ndim == 4 and target.ndim == 4 and pred.shape[2:] != target.shape[2:]:
            pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=False)
        return pred

    def _built_l2(self) -> nn.Module:
        """The built l2 module under whichever spelling the arm declared, else a plain MSE."""
        # Keyed by canonical name: the builder keys by declared spelling (mse or l2).
        return next(
            (fn for name, fn in self.losses.items() if canonical_loss_name(name) == "l2"),
            nn.MSELoss(),
        )

    def _compute_latent_losses(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Compute MSE losses on style and content codes."""
        components: dict[str, torch.Tensor] = {}
        mse_fn = self._built_l2()

        s_a, s_b = kwargs.get("s_a"), kwargs.get("s_b")
        c_a, c_b = kwargs.get("c_a"), kwargs.get("c_b")
        s_a_recon, s_b_recon = kwargs.get("s_a_recon"), kwargs.get("s_b_recon")
        c_a_recon, c_b_recon = kwargs.get("c_a_recon"), kwargs.get("c_b_recon")

        if s_a_recon is not None and s_a is not None:
            components["style_consistency"] = mse_fn(self._align_spatial(s_a_recon, s_a), s_a)
        if s_b_recon is not None and s_b is not None:
            components["style_consistency"] = components.get("style_consistency", 0.0) + mse_fn(
                self._align_spatial(s_b_recon, s_b), s_b
            )

        if c_a_recon is not None and c_a is not None:
            # PatchNCE on Content Features (Replaces pixel-wise Cycle Consistency)
            # c_a: [B, C, H, W] features from real
            # c_a_recon: [B, C, H, W] features from fake
            feat_real = c_a
            feat_fake = self._align_spatial(c_a_recon, c_a)

            b, c = feat_real.shape[:2]
            # Flatten spatial dimensions: [B, C, H*W] -> [B, H*W, C]
            feat_real_flat = feat_real.view(b, c, -1).transpose(1, 2)
            feat_fake_flat = feat_fake.view(b, c, -1).transpose(1, 2)

            # L2 Normalize features for cosine similarity
            feat_real_norm = F.normalize(feat_real_flat, p=2, dim=-1)
            feat_fake_norm = F.normalize(feat_fake_flat, p=2, dim=-1)

            tau = 0.07  # Temperature parameter
            # Maximize Mutual Information between corresponding spatial locations.
            # A full [B, H*W, H*W] logits matrix would OOM at typical resolutions
            # (256*256 -> a 65536x65536 matrix), so we sample patches per batch
            # element below and build the small [N, N] logits there.
            components["patch_nce"] = _patch_nce(feat_real_norm, feat_fake_norm, tau)

        if c_b_recon is not None and c_b is not None:
            feat_real_b = c_b
            feat_fake_b = self._align_spatial(c_b_recon, c_b)

            b, c = feat_real_b.shape[:2]
            feat_real_flat_b = feat_real_b.view(b, c, -1).transpose(1, 2)
            feat_fake_flat_b = feat_fake_b.view(b, c, -1).transpose(1, 2)

            feat_real_norm_b = F.normalize(feat_real_flat_b, p=2, dim=-1)
            feat_fake_norm_b = F.normalize(feat_fake_flat_b, p=2, dim=-1)

            patch_nce_b = _patch_nce(feat_real_norm_b, feat_fake_norm_b, 0.07)

            if "patch_nce" in components:
                components["patch_nce"] = components["patch_nce"] + patch_nce_b
            else:
                components["patch_nce"] = patch_nce_b

        return components

    def _compute_physics_losses(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Compute Bloch regression and bias field penalty."""
        components: dict[str, torch.Tensor] = {}
        mse_fn = self._built_l2()

        p_a, p_a_pred = kwargs.get("p_a"), kwargs.get("p_a_pred")
        if p_a is not None and p_a_pred is not None:
            components["bloch_regression"] = mse_fn(p_a_pred, p_a)

        tissue_params_a = kwargs.get("tissue_params_a")
        # No schema field declares this weight, so it fires only once the table carries it.
        if (
            tissue_params_a is not None
            and "tv_bias_field" in self._weight_table
            and "bias_field" in tissue_params_a
        ):
            bf = tissue_params_a["bias_field"]
            if bf.ndim == 4:
                tv_loss = torch.mean((bf[:, :, :, :-1] - bf[:, :, :, 1:]) ** 2) + torch.mean(
                    (bf[:, :, :-1, :] - bf[:, :, 1:, :]) ** 2
                )
                components["tv_bias_field"] = tv_loss

        return components

    def _compute_structural_losses(
        self, pred: torch.Tensor, target: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Every other built image loss the arm declares, scored on ``(pred, target)``."""
        loss_type = self.config.losses.reconstruction.loss_type
        declared = [
            entry.name
            for entry in getattr(self.config.losses, "image_losses", None) or []
            if entry.enabled and entry.weight > 0
        ]
        names = declared if declared else _LEGACY_STRUCTURAL
        return {
            name: self.losses[name](pred, target)
            for name in names
            if name in self.losses
            and name != loss_type
            and canonical_loss_name(name) != "adversarial"
        }

    def _compute_kl_losses(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Compute KL divergence with capacity scheduling."""
        components: dict[str, torch.Tensor] = {}
        kl_div = kwargs.get("kl_div")

        if kl_div is None:
            mu_a, logvar_a = kwargs.get("mu_a"), kwargs.get("logvar_a")
            if mu_a is not None and logvar_a is not None:
                # [FIX] Constrain logvar to prevent e^logvar gradient singularities.
                # e^20 ≈ 4.85e8 → catastrophic. e^6 ≈ 403 → safe upper bound.
                logvar_a_c = torch.clamp(logvar_a, min=-10.0, max=6.0)
                mu_a_c = torch.clamp(mu_a, min=-50.0, max=50.0)
                kl_div = (
                    -0.5
                    * torch.sum(1 + logvar_a_c - mu_a_c.pow(2) - logvar_a_c.exp(), dim=1).mean()
                )

            mu_b, logvar_b = kwargs.get("mu_b"), kwargs.get("logvar_b")
            if mu_b is not None and logvar_b is not None:
                logvar_b_c = torch.clamp(logvar_b, min=-10.0, max=6.0)
                mu_b_c = torch.clamp(mu_b, min=-50.0, max=50.0)
                kl_b = (
                    -0.5
                    * torch.sum(1 + logvar_b_c - mu_b_c.pow(2) - logvar_b_c.exp(), dim=1).mean()
                )
                kl_div = (kl_div + kl_b) / 2 if kl_div is not None else kl_b

        if kl_div is not None:
            latent_cfg = self.config.losses.latent if self.config.losses else None
            if latent_cfg and getattr(latent_cfg, "use_capacity_scheduling", False):
                c_max = getattr(latent_cfg, "kl_capacity_target", 20.0)
                warmup = getattr(latent_cfg, "kl_capacity_warmup_steps", 10000)
                current_c = c_max * min(kwargs.get("iteration", 0) / (warmup + 1e-6), 1.0)
                kl_div = torch.abs(kl_div - current_c)
            components["kl"] = kl_div
        return components

    def _get_loss_weight(
        self, loss_name: str, epoch: int = 0, *, iteration: int, **kwargs: Any
    ) -> float:
        """The shared table's weight, shaped over epochs by the optional curriculum.

        The curriculum acts on the declared reconstruction loss only: its declared weight
        holds for ``curriculum_warmup_epochs``, then decays on a cosine to
        ``curriculum_l1_end_weight`` at ``curriculum_max_epochs`` and stays there. A zero
        weight (disabled, warm-up gate) and a ``loss_schedule`` override are left alone.
        """
        weight = super()._get_loss_weight(loss_name, epoch=epoch, iteration=iteration)
        recon_cfg = self.config.losses.reconstruction
        if (
            not recon_cfg.use_curriculum_scheduling
            or weight == 0.0
            or canonical_loss_name(loss_name) != canonical_loss_name(recon_cfg.loss_type)
            or self._scheduled_override(loss_name) is not None
        ):
            return weight
        warmup = recon_cfg.curriculum_warmup_epochs
        if epoch < warmup:
            return weight
        end = recon_cfg.curriculum_l1_end_weight
        p = min((epoch - warmup) / max(recon_cfg.curriculum_max_epochs - warmup, 1e-6), 1.0)
        return end + (weight - end) * 0.5 * (1.0 + math.cos(math.pi * p))

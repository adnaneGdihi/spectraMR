"""GAN loss library with strategies and a composite interface.

Provides both a flexible strategy-based system and a small compatibility
facade used by tests (CompositeLoss, LossConfig, etc.).
"""

import enum
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F
from torch import autograd, nn

from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.metrics.diagnostic_columns import GP_NORM_COLUMN
from spectramr.models.losses.elementary import shared_loss

# Import SSOT Perceptual Loss
from spectramr.models.losses.perceptual_loss import PerceptualLoss, rss_magnitude
from spectramr.models.losses.registry import register_loss

logger = logging.getLogger(__name__)

# Adversarial loss strategies


class AdversarialLossStrategy(nn.Module):
    """AdversarialLossStrategy class."""

    #: Whether ``compute_generator_loss`` needs the critic's scores on REAL samples.
    requires_real_outputs: ClassVar[bool] = False

    def compute_generator_loss(self, fake_outputs_d: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError(
            "Subclasses of AdversarialLossStrategy must implement "
            "`compute_generator_loss` to define how generator loss is calculated.",
        )

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "Subclasses of AdversarialLossStrategy must implement "
            "`compute_discriminator_loss` to define how discriminator loss is calculated.",
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Dummy forward to handle being called like a standard loss (pred, target)
        during validation loops."""
        device = (
            args[0].device if args and isinstance(args[0], torch.Tensor) else torch.device("cpu")
        )
        return torch.tensor(0.0, device=device)


@register_loss(name="gan_standard", domain="agnostic")
class StandardGANLoss(AdversarialLossStrategy):
    """Vanilla GAN with BCEWithLogitsLoss and optional label smoothing."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss()
        self.label_smoothing = label_smoothing

    def compute_generator_loss(self, fake_outputs_d: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        real_target = 1.0 - self.label_smoothing
        out: torch.Tensor = self.loss(fake_outputs_d, torch.full_like(fake_outputs_d, real_target))
        return out

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A non-finite term is returned as it is: the step executor's loss guard
        (or the AMP scaler) owns the response, and a substituted zero would stop
        the critic training without any signal (non-negotiable 3).
        """
        real_target = 1.0 - self.label_smoothing
        fake_target = 0.0 + self.label_smoothing
        real_loss: torch.Tensor = self.loss(
            real_outputs_d,
            torch.full_like(real_outputs_d, real_target),
        )
        fake_loss: torch.Tensor = self.loss(
            fake_outputs_d,
            torch.full_like(fake_outputs_d, fake_target),
        )
        return real_loss, fake_loss


def _sum_critic_logits(logits: Any) -> torch.Tensor:
    """Sum of a critic's logits; a multi-scale critic returns one tensor per scale."""
    if torch.is_tensor(logits):
        return logits.sum()
    if isinstance(logits, (list, tuple)) and logits and all(torch.is_tensor(t) for t in logits):
        return torch.stack([t.sum() for t in logits]).sum()
    raise TypeError(
        "R1 regularisation needs the critic to return a tensor or a flat sequence of "
        f"tensors (one per scale); got {type(logits).__name__}."
    )


@register_loss(name="r1_regularization", domain="agnostic")
class R1RegularizationLoss(nn.Module):
    r"""R1 Regularization for GANs.

    Penalizes gradients of the discriminator to stabilize training.
    Loss = 0.5 * ||grad(D(real))||^2

    NOTE: this is R1 (grad penalty on *real* samples only, driving ‖∇D‖→0),
    NOT WGAN-GP (interpolates real↔fake, drives ‖∇D‖→1). The two are distinct
    regularizers. ``gradient_penalty`` was an alias here and silently handed R1
    to anyone asking for WGAN-GP (issue #191); it is removed so the registry
    fails loud on the ambiguous name. The genuine two-sided penalty lives in
    :func:`gradient_penalty_loss` and is applied by ``CompositeGANLoss``.
    Mathematical Formulation:
    .. math::

        \mathcal{L}_{R1} = \frac{\gamma}{2} \mathbb{E}_{x} \left[ \| \nabla_x D(x) \|_2^2 \right]
    """

    def __init__(self, weight: float = 10.0):
        super().__init__()
        self.weight = weight

    def forward(
        self,
        discriminator: Any,
        real_images: torch.Tensor,
        *args: Any,
        critic_cond: "Mapping[str, Any] | None" = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Args:
            discriminator: Discriminator network (or prediction tensor in dummy calls)
            real_images: Real input images [B, C, H, W] (or target tensor in dummy calls)
            critic_cond: Conditioning for the ``discriminator(real_images)`` call
                below (#1931). An explicit parameter rather than a read out of
                ``**kwargs``: this signature already absorbs stray keywords
                silently, so a caller that passed conditioning would have had it
                accepted and dropped, and the penalty would have regularized a
                gradient the critic never takes. ``None`` reproduces the
                unconditioned call exactly.
        """
        if self.weight <= 0:
            return torch.tensor(
                0.0,
                device=(
                    real_images.device if hasattr(real_images, "device") else torch.device("cpu")
                ),
            )

        # Safety check: if discriminator is not a Module, this was likely called
        # generically during validation iteration (i.e. loss_fn(pred, target)).
        if not isinstance(discriminator, nn.Module):
            dev = discriminator.device if hasattr(discriminator, "device") else torch.device("cpu")
            return torch.tensor(0.0, device=dev)

        return self.scored(discriminator, real_images, critic_cond)[1]

    def scored(
        self,
        critic: "Callable[..., Any]",
        real_images: torch.Tensor,
        critic_cond: "Mapping[str, Any] | None" = None,
    ) -> tuple[Any, torch.Tensor]:
        """The critic's output on ``real_images`` and the weighted penalty, from one forward."""
        # Full precision, outside autocast: a half-precision double backward under-/overflows
        # and its penalty would bypass the GradScaler's scaling.
        with torch.autocast(device_type=real_images.device.type, enabled=False):
            real = real_images.detach()
            if real.dtype in (torch.float16, torch.bfloat16):
                real = real.float()
            # A detached leaf: the caller's batch is not switched to requires_grad and the
            # penalty cannot reach whatever produced it.
            real = real.requires_grad_(True)
            logits = critic(real, **(critic_cond or {}))
            logits_sum = _sum_critic_logits(logits)
            # ``create_graph``: the penalty is differentiated again, w.r.t. the critic's weights.
            (grads,) = torch.autograd.grad(
                outputs=logits_sum, inputs=real, create_graph=True, allow_unused=True
            )
            if grads is None:
                raise RuntimeError(
                    "R1 regularisation: the critic's output does not depend on its real input, "
                    "so there is no gradient to penalise."
                )
            # ``(g.conj() * g).real`` is the squared Euclidean norm over the real view, so a
            # complex critic input (#1931) yields a real penalty; a non-finite value is left
            # for the step guard.
            grads = grads.flatten(1)
            r1_penalty = 0.5 * (grads.conj() * grads).real.sum(dim=1).mean()
        return logits, self.weight * r1_penalty


@register_loss(name="gan_lsgan", domain="agnostic")
class LSGANLoss(AdversarialLossStrategy):
    """Least Squares GAN (LSGAN) loss implementation.

    This loss function helps to stabilize GAN training by using a least squares
    loss instead of cross-entropy, penalizing predictions based on their distance
    from the decision boundary.

    Attributes:
        label_smoothing (float): Factor to smooth real labels. Real labels
            will be (1.0 - label_smoothing). Defaults to 0.0.
    """

    def __init__(self, label_smoothing: float = 0.0):
        """Initializes the LSGAN loss.

        Args:
            label_smoothing (float, optional): Smoothing factor for labels. Defaults to 0.0.
        """
        super().__init__()
        self.label_smoothing = label_smoothing

    def compute_generator_loss(self, fake_outputs_d: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        real_target = 1.0 - self.label_smoothing
        return torch.mean((fake_outputs_d - real_target) ** 2)

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_target = 1.0 - self.label_smoothing
        fake_target = 0.0 + self.label_smoothing
        real_loss = torch.mean((real_outputs_d - real_target) ** 2)
        fake_loss = torch.mean((fake_outputs_d - fake_target) ** 2)
        return real_loss, fake_loss


@register_loss(name="gan_ralsgan", domain="agnostic")
class RALSGANLoss(AdversarialLossStrategy):
    r"""RALSGANLoss class.
    Mathematical Formulation:
    .. math::

        \mathcal{L}_{RALSGAN} = \mathbb{E}[(D(x) - \mathbb{E}[D(\hat{x})] - 1)^2] + \mathbb{E}[(D(\hat{x}) - \mathbb{E}[D(x)] + 1)^2]
    """

    requires_real_outputs: ClassVar[bool] = True

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def compute_generator_loss(
        self,
        fake_outputs_d: torch.Tensor,
        real_outputs_d: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if real_outputs_d is None:
            raise ValueError("RALSGAN requires real_outputs_d for generator loss")
        # Relativistic average margins are a fixed ±1 (Jolicoeur-Martineau);
        # label_smoothing is NOT part of RaLSGAN. The pre-fix code substituted
        # ``fake_target`` (= label_smoothing) for the relativistic ``+1`` term,
        # pushing toward the mean instead of the margin.
        mean_fake = torch.mean(fake_outputs_d)
        mean_real = torch.mean(real_outputs_d)
        loss_fake = torch.mean((fake_outputs_d - mean_real - 1.0) ** 2)
        loss_real = torch.mean((real_outputs_d - mean_fake + 1.0) ** 2)
        return (loss_real + loss_fake) * 0.5

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Relativistic average margins are a fixed ±1 (see generator loss). Both
        # batch means stay in the graph, as in the objective the docstring states.
        mean_fake = torch.mean(fake_outputs_d)
        mean_real = torch.mean(real_outputs_d)
        loss_real = torch.mean((real_outputs_d - mean_fake - 1.0) ** 2)
        loss_fake = torch.mean((fake_outputs_d - mean_real + 1.0) ** 2)
        return loss_real, loss_fake


@register_loss(name="gan_wgan", domain="agnostic")
class WGANLoss(AdversarialLossStrategy):
    """WGANLoss class."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def compute_generator_loss(self, fake_outputs_d: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return -torch.mean(fake_outputs_d)

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return -torch.mean(real_outputs_d), torch.mean(fake_outputs_d)


@register_loss(name="gan_hinge", domain="agnostic")
class HingeLoss(AdversarialLossStrategy):
    """Hinge loss implementation for GANs.

    This loss function effectively pushes predictions beyond a margin of 1.0,
    which is often used in combination with Spectral Normalization for
    stable training in modern GAN architectures (like SAGAN, BigGAN).

    Attributes:
        label_smoothing (float): Unused in standard Hinge loss, but kept
            for API compatibility. Defaults to 0.0.
    """

    def __init__(self, label_smoothing: float = 0.0):
        """Initializes the Hinge loss.

        Args:
            label_smoothing (float, optional): Smoothing factor. Defaults to 0.0.
        """
        super().__init__()
        self.label_smoothing = label_smoothing

    def compute_generator_loss(self, fake_outputs_d: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return -torch.mean(fake_outputs_d)

    def compute_discriminator_loss(
        self, real_outputs_d: torch.Tensor, fake_outputs_d: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Canonical hinge margins are ±1 (Lim & Ye / SAGAN / BigGAN):
        #   L_D = E[relu(1 - D(real))] + E[relu(1 + D(fake))].
        # label_smoothing applies one-sided to the REAL margin only (Salimans
        # 2016); the fake side keeps the fixed +1 margin. The pre-fix fake term
        # ``relu(D(fake) + label_smoothing)`` dropped that margin entirely.
        real_target = 1.0 - self.label_smoothing
        real_loss = torch.mean(F.relu(real_target - real_outputs_d))
        fake_loss = torch.mean(F.relu(1.0 + fake_outputs_d))
        return real_loss, fake_loss


def gradient_penalty_loss(
    discriminator: Callable[..., torch.Tensor],
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    eps: float = 1e-8,
    critic_cond: "Mapping[str, Any] | None" = None,
) -> torch.Tensor:
    """The WGAN-GP penalty alone; see :func:`gradient_penalty_with_norm`."""
    return gradient_penalty_with_norm(
        discriminator, real_data, fake_data, eps=eps, critic_cond=critic_cond
    )[0]


def gradient_penalty_with_norm(
    discriminator: Callable[..., torch.Tensor],
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    eps: float = 1e-8,
    critic_cond: "Mapping[str, Any] | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WGAN-GP: penalise the critic gradient norm away from 1 on interpolates.

    This is the **fourth** critic call on a discriminator step -- ``real``,
    ``fake``, R1 and this one -- and it is the one the conditioning seam missed
    (#1931). ``critic_cond`` is forwarded here exactly as the real and fake
    calls forward it, so a critic declaring ``supports_contrast_conditioning``
    is scored under its condition instead of raising on step 1. Passing
    ``None`` reproduces the old unconditioned call byte-for-byte, which is what
    every caller outside :class:`CompositeGANLoss` still does.

    Real and fake share one payload (see
    ``UnifiedGANLossComputer.compute_discriminator_loss``), so a point on the
    segment between them carries that same payload -- there is no interpolation
    to do on the condition itself.

    **The norm is complex-safe.** ``_align_for_critic`` (#1920) hands this
    function complex tensors whenever the configured critic declares
    ``accepts_complex``, and ``autograd.grad`` then returns a complex gradient.
    ``grads ** 2`` on a complex tensor is the complex square
    ``a**2 - b**2 + 2abi``, not ``a**2 + b**2``: the penalty came out complex,
    ``d_total_loss`` with it, and ``backward()`` died with "grad can be
    implicitly created only for real scalar outputs but got torch.complex64".
    Under torch's convention a real loss gives ``g = dL/da + i * dL/db``, so
    ``(g.conj() * g).real`` is ``(dL/da)**2 + (dL/db)**2`` -- the squared
    Euclidean norm over the real view -- and is identical to ``g ** 2`` when
    ``g`` is real. It is preferred over ``g.abs() ** 2`` because ``abs`` is not
    differentiable at zero, and ``create_graph=True`` differentiates through it.

    Args:
        discriminator (Any): The critic; called once, on the interpolates.
        real_data (Any): Real samples in the critic's own domain.
        fake_data (Any): Generated samples, same domain and shape.
        eps (Any): Added under the square root so its gradient stays finite.
        critic_cond (Any): Keyword payload forwarded to the critic, or ``None``.
    Returns:
        ``(penalty, mean gradient norm)``: the scalar penalty, always real whatever the
        input dtype, and the detached batch mean of the per-sample norm it penalises.
    """
    batch = real_data.size(0)
    # Full precision, outside autocast, as R1: a half-precision double backward
    # under-/overflows and would bypass the GradScaler's scaling.
    with torch.autocast(device_type=real_data.device.type, enabled=False):
        real, fake = real_data.detach(), fake_data.detach()
        if real.dtype in (torch.float16, torch.bfloat16):
            real, fake = real.float(), fake.float()
        # One coefficient per sample at any rank: a fixed (B, 1, 1, 1) aligned against
        # a 5-D volume indexes alpha by channel. Detached inputs keep the penalty a
        # critic-only regularizer.
        alpha = torch.rand((batch,) + (1,) * (real.dim() - 1), device=real.device)
        interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
        per_sample = _per_sample_critic_value(discriminator(interp, **(critic_cond or {})), batch)
        grads = autograd.grad(
            outputs=per_sample,
            inputs=interp,
            grad_outputs=torch.ones_like(per_sample),
            create_graph=True,
            retain_graph=True,
        )[0]
        grads = grads.reshape(batch, -1)
        grad_norm = torch.sqrt(torch.sum((grads.conj() * grads).real, dim=1) + eps)
        return ((grad_norm - 1) ** 2).mean(), grad_norm.detach().mean()


def _per_sample_critic_value(logits: Any, batch: int) -> torch.Tensor:
    """Per-sample critic value: the mean over each output map, summed over scales.

    The mean is the quantity WGANLoss scores; differentiating the map's SUM constrained a
    function P times larger for a P-patch critic. A multi-scale critic returns one map
    per scale, as for R1 (``_sum_critic_logits``).
    """
    if torch.is_tensor(logits):
        return logits.reshape(batch, -1).mean(dim=1)
    if isinstance(logits, (list, tuple)) and logits and all(torch.is_tensor(t) for t in logits):
        return torch.stack([t.reshape(batch, -1).mean(dim=1) for t in logits]).sum(dim=0)
    raise TypeError(
        "The gradient penalty needs the critic to return a tensor or a flat sequence of "
        f"tensors (one per scale); got {type(logits).__name__}."
    )


_SSIM_IMPORT_HINT = (
    "CompositeGANLoss: lambda_ssim/lambda_ms_ssim > 0 requires "
    "spectramr.models.losses.ssim_loss, an in-repo module. An ImportError "
    "here indicates a broken installation — reinstall with:\n"
    '    pip install -e ".[dev]"'
)

_LPIPS_INSTALL_HINT = (
    "CompositeGANLoss: lambda_lpips > 0 requires the 'lpips' package. "
    "Install with:\n"
    "    pip install lpips"
)


# The composite's own LPIPS network when no ``lpips`` list entry configures one; the standalone
# ``lpips`` loss defaults to ``alex``, and existing GAN arms were trained against ``vgg`` here.
COMPOSITE_LPIPS_NET = "vgg"


@register_loss(name="gan_composite", domain="agnostic")
class CompositeGANLoss(nn.Module):
    r"""CompositeGANLoss class.
    Mathematical Formulation:
    .. math::

        \mathcal{L}_{CompositeGAN} = \sum_i w_i \mathcal{L}_{GAN}^{(i)}"""

    def __init__(
        self,
        adv_strategy: AdversarialLossStrategy,
        perceptual_loss: nn.Module | None,
        lambda_l1: float,
        lambda_perceptual: float,
        lambda_adv: float,
        lambda_feat_match: float,
        lambda_gp: float,
        lambda_ssim: float = 0.0,
        lambda_lpips: float = 0.0,
        critic_loss_weight: float | None = None,
        ssim_loss: nn.Module | None = None,
        ms_ssim_loss: nn.Module | None = None,
        lpips_loss: nn.Module | None = None,
        **kwargs: Any,
    ):
        """
        Args:
            ssim_loss, ms_ssim_loss, lpips_loss: Modules the loss builder built from the list
                entries (with their ``kwargs:``). ``None`` builds the default module.
            critic_loss_weight: Weight of the discriminator's own real/fake loss. ``None``
                scales it by ``lambda_adv``, as the generator's adversarial term is.
        """
        super().__init__()
        self.adv_strategy = adv_strategy
        self.perceptual_loss = perceptual_loss
        # Use unified loss factory for L1 loss (SSOT)
        from .registry import create_loss

        self.l1_loss = create_loss("l1")
        self.complex_l1_loss = create_loss("complex_l1")
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_adv = lambda_adv
        self.critic_loss_weight = lambda_adv if critic_loss_weight is None else critic_loss_weight
        self.lambda_feat_match = lambda_feat_match
        self.lambda_gp = lambda_gp
        self.lambda_ssim = lambda_ssim
        self.lambda_lpips = lambda_lpips
        self.lambda_ms_ssim = kwargs.get("lambda_ms_ssim", 0.0)

        # A lambda > 0 advertises the mechanism: failing to build it must
        # RAISE, never silently zero the weight or skip the term at forward
        # time (pitfall #9/#16). Deferred imports avoid circular imports.
        self.ssim_loss: nn.Module | None = None
        self.ms_ssim_loss: nn.Module | None = None
        self.lpips_loss: nn.Module | None = None
        if lambda_ssim > 0:
            try:
                from .ssim_loss import SSIMLoss
            except ImportError as exc:
                raise ImportError(_SSIM_IMPORT_HINT) from exc
            self.ssim_loss = ssim_loss if ssim_loss is not None else SSIMLoss()

        if self.lambda_ms_ssim > 0:
            try:
                from .ssim_loss import MSSSIMLoss
            except ImportError as exc:
                raise ImportError(_SSIM_IMPORT_HINT) from exc
            self.ms_ssim_loss = ms_ssim_loss if ms_ssim_loss is not None else MSSSIMLoss()

        if lambda_lpips > 0:
            try:
                # LPIPSLoss (not create_lpips_loss) so a missing `lpips`
                # package raises here instead of degrading to L1.
                from .lpips_loss import LPIPSLoss

                self.lpips_loss = (
                    lpips_loss if lpips_loss is not None else LPIPSLoss(net=COMPOSITE_LPIPS_NET)
                )
            except ImportError as exc:
                raise ImportError(_LPIPS_INSTALL_HINT) from exc

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Dummy forward for audit compliance.

        Args:
            None
        """
        # Return 0.0 scalar tensor on correct device
        if args and isinstance(args[0], torch.Tensor):
            return torch.tensor(0.0, device=args[0].device)
        return torch.tensor(0.0)

    @property
    def requires_real_outputs(self) -> bool:
        """Whether the generator loss needs the critic's scores on real samples."""
        return self.adv_strategy.requires_real_outputs

    def _feature_matching_loss(
        self,
        real_feats: Sequence[torch.Tensor] | None,
        fake_feats: Sequence[torch.Tensor] | None,
    ) -> torch.Tensor:
        if not real_feats or not fake_feats:
            present = real_feats or fake_feats
            dev = present[0].device if present else torch.device("cpu")
            return torch.tensor(0.0, device=dev)
        loss = torch.tensor(0.0, device=real_feats[0].device)
        for rf, ff in zip(real_feats, fake_feats, strict=False):
            loss = loss + self.l1_loss(ff, rf.detach())
        return loss / len(real_feats)

    def compute_generator_loss(
        self,
        fake_outputs_d: torch.Tensor,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        real_outputs_d: torch.Tensor | None = None,
        fake_features_d: Sequence[torch.Tensor] | None = None,
        real_features_d: Sequence[torch.Tensor] | None = None,
        adversarial_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            adversarial_only: Return only the terms that need the critic (``g_adv_loss``,
                ``feat_match_loss``). ``UnifiedGANLossComputer`` owns the
                reconstruction-side terms and passes ``True``, so none is computed twice.
        """
        losses: dict[str, torch.Tensor] = {}
        reconstruction_side = not adversarial_only
        if isinstance(self.adv_strategy, RALSGANLoss):
            g_adv = self.adv_strategy.compute_generator_loss(
                fake_outputs_d=fake_outputs_d,
                real_outputs_d=real_outputs_d,
            )
        else:
            g_adv = self.adv_strategy.compute_generator_loss(
                fake_outputs_d=fake_outputs_d,
            )
        losses["g_adv_loss"] = g_adv * self.lambda_adv

        if reconstruction_side:
            # Use ComplexL1Loss if inputs are complex (Fix 9: Phase Blindness)
            if fake_images.is_complex() or (
                fake_images.dim() == 4 and fake_images.shape[1] % 2 == 0
            ):
                l1 = self.complex_l1_loss(fake_images, real_images)
            else:
                l1 = self.l1_loss(fake_images, real_images)
            losses["l1_loss"] = l1 * self.lambda_l1

            if self.lambda_perceptual > 0 and self.perceptual_loss:
                p_loss = self.perceptual_loss(fake_images, real_images)
                if isinstance(p_loss, tuple):
                    p_loss = p_loss[0]
                losses["perceptual_loss"] = p_loss * self.lambda_perceptual
            else:
                losses["perceptual_loss"] = torch.tensor(0.0, device=real_images.device)

        if self.lambda_feat_match > 0 and fake_features_d and real_features_d:
            losses["feat_match_loss"] = (
                self._feature_matching_loss(real_features_d, fake_features_d)
                * self.lambda_feat_match
            )
        else:
            losses["feat_match_loss"] = torch.tensor(0.0, device=real_images.device)

        if reconstruction_side:
            if self.lambda_ssim > 0 and self.ssim_loss:
                losses["ssim_loss"] = self.ssim_loss(fake_images, real_images) * self.lambda_ssim
            else:
                losses["ssim_loss"] = torch.tensor(0.0, device=real_images.device)

            if self.lambda_ms_ssim > 0 and self.ms_ssim_loss:
                losses["ms_ssim_loss"] = (
                    self.ms_ssim_loss(fake_images, real_images) * self.lambda_ms_ssim
                )
            else:
                losses["ms_ssim_loss"] = torch.tensor(0.0, device=real_images.device)

            if self.lambda_lpips > 0 and self.lpips_loss:
                losses["lpips_loss"] = self.lpips_loss(fake_images, real_images) * self.lambda_lpips
            else:
                losses["lpips_loss"] = torch.tensor(0.0, device=real_images.device)
        terms = list(losses.values())
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        losses["g_total_loss"] = total
        return losses

    def compute_discriminator_loss(
        self,
        real_outputs_d: torch.Tensor,
        fake_outputs_d: torch.Tensor,
        discriminator: nn.Module,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        critic_cond: "Mapping[str, Any] | None" = None,
    ) -> dict[str, torch.Tensor]:
        """``real_outputs_d``/``fake_outputs_d`` were already scored by the
        caller, so ``discriminator`` is used for one thing here: the gradient
        penalty's own call on the interpolates. ``critic_cond`` exists for that
        single call (#1931) -- declared explicitly rather than absorbed into
        ``**kwargs`` so that an implementer which cannot honour it fails at the
        call rather than dropping the payload silently.

        Args:
            critic_cond (Optional[Mapping[str, Any]]): Conditioning forwarded to
                the gradient penalty's critic call; ``None`` leaves it
                unconditioned, as every non-conditioned arm expects.
        """
        real_loss, fake_loss = self.adv_strategy.compute_discriminator_loss(
            real_outputs_d=real_outputs_d,
            fake_outputs_d=fake_outputs_d,
        )
        losses: dict[str, torch.Tensor] = {
            "d_loss_real": real_loss * self.critic_loss_weight,
            "d_loss_fake": fake_loss * self.critic_loss_weight,
        }
        total = losses["d_loss_real"] + losses["d_loss_fake"]
        if self.lambda_gp > 0:
            gp, grad_norm = gradient_penalty_with_norm(
                discriminator, real_images, fake_images, critic_cond=critic_cond
            )
            losses["gp_loss"] = gp * self.lambda_gp
            total = total + losses["gp_loss"]
            # A diagnostic, not a loss: UnifiedGANLossComputer moves it to its metrics.
            losses[GP_NORM_COLUMN] = grad_norm
        losses["d_total_loss"] = total
        return losses


# Backward-compatible small facade for tests


class GANLossType(enum.Enum):
    """GANLossType class."""

    standard = "standard"
    wgan_gp = "wgan-gp"
    hinge = "hinge"
    lsgan = "lsgan"
    feature_matching = "feature_matching"
    spectral_norm = "spectral_norm"


@dataclass
class LossConfig:
    """LossConfig class."""

    gan_loss_type: str = "standard"
    lambda_l1: float = 10.0
    lambda_perceptual: float = 0.0
    lambda_adv: float = 1.0
    lambda_feature_match: float = 0.0
    lambda_gp: float = 10.0
    lambda_ssim: float = 0.0
    lambda_lpips: float = 0.0


class VGG19FeatureExtractor(nn.Module):
    """VGG19 feature extractor for perceptual features.

    Returns list of feature maps at multiple VGG19 layers.
    Handles 1-channel, 2-channel (k-space), and 3-channel inputs.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, use_input_norm: bool = True, feature_layers: list[str] | None = None):
        """Initialize VGG19 feature extractor.

        Args:
            use_input_norm: Whether to normalize input with ImageNet stats.
            feature_layers: Which layers to extract. Default: relu1_2, relu2_2, relu3_3, relu4_3, relu5_4
        """
        try:
            from torchvision import models  # type: ignore[import-untyped]
        except (ImportError, RuntimeError) as exc:  # pragma: no cover
            raise ImportError(
                "VGG19FeatureExtractor requires torchvision, which is a core "
                "dependency (see pyproject.toml) -- this failure means the "
                "install is broken or ABI-mismatched, not that an extra is "
                "missing. torchvision ships compiled ops built against a fixed "
                "torch ABI, so it must resolve from the same index as torch "
                "('pytorch-cu126' in [tool.uv.sources]); a torchvision resolved "
                "from PyPI instead raises RuntimeError: operator torchvision::nms "
                "does not exist. Reinstall torch and torchvision together from "
                "that index."
            ) from exc

        super().__init__()
        self.use_input_norm = use_input_norm

        if feature_layers is None:
            feature_layers = ["relu1_2", "relu2_2", "relu3_3", "relu4_3", "relu5_4"]
        self.feature_layers = feature_layers

        # Load VGG19 features. Modern weights= API only — the deleted
        # `pretrained=True` fallback masked the real error (a weights-download
        # failure surfaced as a second exception from the fallback arm).
        # Corrected 2026-08-13: this comment previously said that kwarg "raises
        # TypeError on torchvision >= 0.15". Measured on the pinned 0.28.0, it
        # does not — it is deprecated (two UserWarnings), not removed (#961).
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features

        self.vgg_layers = vgg
        self.vgg_layers.eval()

        # Freeze parameters
        for param in self.vgg_layers.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Layer name to VGG index mapping
        self.layer_indices = {
            "relu1_1": 1,
            "relu1_2": 3,
            "relu2_1": 6,
            "relu2_2": 8,
            "relu3_1": 11,
            "relu3_2": 13,
            "relu3_3": 15,
            "relu3_4": 17,
            "relu4_1": 20,
            "relu4_2": 22,
            "relu4_3": 24,
            "relu4_4": 26,
            "relu5_1": 29,
            "relu5_2": 31,
            "relu5_3": 33,
            "relu5_4": 35,
        }

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract features from input.

        Args:
            x: Input tensor [B, C, H, W] where C can be 1, 2, or 3.

        Returns:
            List of feature tensors at specified layers.
        """
        # Handle multi-channel complex data: compute magnitude
        if x.shape[1] % 2 == 0 and not x.is_complex():
            x = rss_magnitude(x).repeat(1, 3, 1, 1)
        # Handle 1-channel grayscale
        elif x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # Normalize with ImageNet stats
        if self.use_input_norm:
            x = (x - self.mean.to(x.device)) / self.std.to(x.device)

        # Extract features
        features = []
        target_indices = {
            self.layer_indices[name] for name in self.feature_layers if name in self.layer_indices
        }

        for idx, layer in enumerate(self.vgg_layers):
            x = layer(x)
            if idx in target_indices:
                features.append(x.clone())

            # Stop early if past all needed layers
            if idx > max(target_indices):
                break

        return features


class VGGPerceptualLoss(PerceptualLoss):
    """VGG19-based perceptual loss. Compatibility wrapper for SSOT PerceptualLoss."""

    def __init__(
        self, _feature_extractor: Any = None, _loss_func: Any = None, _weights: Any = None
    ) -> None:
        super().__init__()


class CompositeLoss(nn.Module):
    r"""A combined loss module encompassing multiple loss components for training.

    This module delegates to underlying adversarial, reconstruction, and perceptual
    losses, aggregating their values based on provided weights to return a unified
    loss signal.

    Attributes:
        config (LossConfig): The configuration governing the active losses and weights.
        adv (AdversarialLossStrategy): The strategy for computing GAN adversarial losses.
        perceptual (nn.Module, optional): An external module computing perceptual loss.
    Mathematical Formulation:
    .. math::

        \mathcal{L}_{Composite} = \sum_i w_i \mathcal{L}_i"""

    def __init__(self, config: LossConfig | None = None):
        """Initializes the composite loss module.

        Args:
            config (LossConfig, optional): The configuration specifying loss weights
                and active strategies. Defaults to an empty LossConfig.
        """
        super().__init__()
        config = config if config is not None else LossConfig()
        self.config = config
        adv = _select_adv_strategy(config.gan_loss_type)
        # A declared perceptual weight whose module cannot be built raises here;
        # swallowing it would train the arm with the term silently at zero.
        perceptual = VGGPerceptualLoss() if config.lambda_perceptual > 0 else None
        self._core: CompositeGANLoss = CompositeGANLoss(
            adv_strategy=adv,
            perceptual_loss=perceptual,
            lambda_l1=config.lambda_l1,
            lambda_perceptual=config.lambda_perceptual,
            lambda_adv=config.lambda_adv,
            lambda_feat_match=config.lambda_feature_match,
            lambda_gp=config.lambda_gp,
            lambda_ssim=config.lambda_ssim,
            lambda_lpips=config.lambda_lpips,
        )

    def compute_generator_loss(
        self,
        fake_outputs: torch.Tensor | None = None,
        real_images: torch.Tensor | None = None,
        fake_images: torch.Tensor | None = None,
        *,
        fake_outputs_d: torch.Tensor | None = None,
        real_outputs: torch.Tensor | None = None,
        fake_features: list[torch.Tensor] | None = None,
        real_features: list[torch.Tensor] | None = None,
        **_unused: object,
    ) -> dict[str, torch.Tensor]:
        resolved_fake = fake_outputs_d if fake_outputs_d is not None else fake_outputs
        if resolved_fake is None:
            raise ValueError(
                (
                    "CompositeLoss.compute_generator_loss requires "
                    "'fake_outputs_d' or positional 'fake_outputs'."
                ),
            )
        if real_images is None or fake_images is None:
            raise ValueError(
                ("CompositeLoss.compute_generator_loss requires 'real_images' and 'fake_images'."),
            )

        out: dict[str, torch.Tensor] = self._core.compute_generator_loss(
            fake_outputs_d=resolved_fake,
            real_images=real_images,
            fake_images=fake_images,
            real_outputs_d=real_outputs,
            fake_features_d=fake_features,
            real_features_d=real_features,
        )

        zero = resolved_fake.new_zeros(())
        total = out.get("g_total_loss")
        if total is None:
            total = sum(out.values(), zero) if out else zero
            out["g_total_loss"] = total

        result: dict[str, torch.Tensor] = dict(out)
        alias_map = {
            "g_loss_total": "g_total_loss",
            "g_loss_adv": "g_adv_loss",
            "g_adv_loss": "g_adv_loss",
            "g_loss_l1": "l1_loss",
            "g_l1_loss": "l1_loss",
            "g_loss_perceptual": "perceptual_loss",
            "g_loss_feat_match": "feat_match_loss",
            "g_loss_ssim": "ssim_loss",
            "g_loss_lpips": "lpips_loss",
        }

        for alias, source in alias_map.items():
            result[alias] = out.get(source, zero.clone())

        return result

    def compute_discriminator_loss(
        self,
        real_outputs: torch.Tensor | None = None,
        fake_outputs: torch.Tensor | None = None,
        discriminator: nn.Module | None = None,
        real_images: torch.Tensor | None = None,
        fake_images: torch.Tensor | None = None,
        *,
        real_outputs_d: torch.Tensor | None = None,
        fake_outputs_d: torch.Tensor | None = None,
        critic_cond: "Mapping[str, Any] | None" = None,
        **_unused: object,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            critic_cond (Optional[Mapping[str, Any]]): Forwarded to the core
                loss, and from there to the gradient penalty's critic call
                (#1931). Named explicitly: ``**_unused`` would have swallowed
                it and left the penalty unconditioned with no error at all.
        """
        resolved_real = real_outputs_d if real_outputs_d is not None else real_outputs
        resolved_fake = fake_outputs_d if fake_outputs_d is not None else fake_outputs
        if resolved_real is None or resolved_fake is None:
            raise ValueError(
                (
                    "CompositeLoss.compute_discriminator_loss requires "
                    "'real_outputs_d'/'fake_outputs_d' or positional inputs."
                ),
            )
        if discriminator is None:
            raise ValueError(
                ("CompositeLoss.compute_discriminator_loss requires a discriminator."),
            )
        if real_images is None or fake_images is None:
            raise ValueError(
                (
                    "CompositeLoss.compute_discriminator_loss requires "
                    "'real_images' and 'fake_images'."
                ),
            )

        out: dict[str, torch.Tensor] = self._core.compute_discriminator_loss(
            real_outputs_d=resolved_real,
            fake_outputs_d=resolved_fake,
            discriminator=discriminator,
            real_images=real_images,
            fake_images=fake_images,
            critic_cond=critic_cond,
        )
        zero = resolved_real.new_zeros(())
        return {
            "d_total_loss": out["d_total_loss"],
            "d_loss_real": out["d_loss_real"],
            "d_loss_fake": out["d_loss_fake"],
            "gp_loss": out.get("gp_loss", zero.clone()),
        }


def _select_adv_strategy(
    name: str,
    label_smoothing: float = 0.0,
) -> AdversarialLossStrategy:
    name = (name or "").lower()
    if "wgan" in name or "wasserstein" in name:
        return WGANLoss(label_smoothing=label_smoothing)
    if "hinge" in name:
        return HingeLoss(label_smoothing=label_smoothing)
    # "ralsgan" contains "lsgan", so the relativistic name is tested first.
    if "ralsgan" in name:
        return RALSGANLoss(label_smoothing=label_smoothing)
    if "lsgan" in name:
        return LSGANLoss(label_smoothing=label_smoothing)
    if name in ("", "standard", "vanilla", "bce"):
        return StandardGANLoss(label_smoothing=label_smoothing)
    raise ValueError(
        f"Unknown gan_loss_type {name!r}: expected one of standard, vanilla, bce, "
        "hinge, lsgan, ralsgan, wgan, wgan-gp."
    )


def create_gan_loss_system(
    gan_loss_type: str,
    model_type: str,
    lambda_l1: float,
    lambda_perceptual: float,
    lambda_adv: float,
    lambda_feat_match: float,
    lambda_gp: float,
    lambda_ssim: float = 0.0,
    *,
    device: str,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    gan_loss_type = gan_loss_type.lower()
    adv_strategy: AdversarialLossStrategy
    if "wgan" in gan_loss_type or "wasserstein" in gan_loss_type:
        adv_strategy = WGANLoss(label_smoothing=label_smoothing)
    elif "hinge" in gan_loss_type:
        adv_strategy = HingeLoss(label_smoothing=label_smoothing)
    elif "ralsgan" in gan_loss_type:
        adv_strategy = RALSGANLoss(label_smoothing=label_smoothing)
    elif "lsgan" in gan_loss_type:
        adv_strategy = LSGANLoss(label_smoothing=label_smoothing)
    elif "standard" in gan_loss_type or "vanilla" in gan_loss_type:
        adv_strategy = StandardGANLoss(label_smoothing=label_smoothing)
    else:
        logger.warning(f"Unknown loss type '{gan_loss_type}', default to 'wgan-gp'.")
        adv_strategy = WGANLoss(label_smoothing=label_smoothing)

    perceptual_loss = None
    if lambda_perceptual > 0:
        # Resolved outside the try: the handler below would turn a raise into a silently
        # disabled perceptual loss.
        effective_device = (
            resolve_torch_device(device, pipeline="train", source="gan_loss(device=)").device
            if torch.device(device).type != "cpu"
            else device
        )
        try:
            # Instantiating PerceptualLoss directly
            perceptual_loss = PerceptualLoss().to(effective_device)
        except Exception as e:
            logger.warning(f"PerceptualLoss init failed: {e}; disabled.")
            lambda_perceptual = 0.0

    if "diffusion" in model_type.lower():
        logger.warning("Diffusion model; disabling adv/perceptual/GP losses.")
        lambda_adv = 0.0
        lambda_perceptual = 0.0
        lambda_gp = 0.0
        lambda_feat_match = 0.0

    composite_loss = CompositeLoss(
        config=LossConfig(
            gan_loss_type=gan_loss_type,
            lambda_l1=lambda_l1,
            lambda_perceptual=lambda_perceptual,
            lambda_adv=lambda_adv,
            lambda_feature_match=lambda_feat_match,
            lambda_gp=lambda_gp,
            lambda_ssim=lambda_ssim,
        ),
    )

    return {
        "loss_function": composite_loss,
        "adversarial_strategy": adv_strategy,
        "perceptual_loss_module": perceptual_loss,
    }


def get_gan_loss(
    name: str,
) -> tuple[
    Callable[..., torch.Tensor],
    Callable[..., torch.Tensor],
]:
    """Simple registry for GAN loss functions.

    Returns a tuple of (discriminator_loss_func, generator_loss_func)
    callables.

    Args:
        name: Loss type name ('bce', 'hinge', 'ralsgan', 'lsgan', 'wgan')

    Returns:
        Tuple of (d_loss_func, g_loss_func) where each is a callable
        that takes discriminator outputs and returns loss

    Raises:
        ValueError: If loss type is not supported

    """
    name = name.lower()

    strategy: AdversarialLossStrategy
    if name in ("bce", "standard", "vanilla"):
        strategy = StandardGANLoss()
    elif name == "hinge":
        strategy = HingeLoss()
    elif name == "ralsgan":
        strategy = RALSGANLoss()
    elif name == "lsgan":
        strategy = LSGANLoss()
    elif name in ("wgan", "wasserstein"):
        strategy = WGANLoss()
    else:
        raise ValueError(
            f"Unsupported GAN loss type: {name}. Supported: bce, hinge, ralsgan, lsgan, wgan",
        )

    def d_loss(real_outputs: torch.Tensor, fake_outputs: torch.Tensor) -> torch.Tensor:
        """Sum of the strategy's real and fake discriminator terms."""
        real_loss, fake_loss = strategy.compute_discriminator_loss(real_outputs, fake_outputs)
        return real_loss + fake_loss

    def g_loss(fake_outputs: torch.Tensor) -> torch.Tensor:
        """The strategy's generator term."""
        return strategy.compute_generator_loss(fake_outputs)

    def g_loss_relativistic(
        fake_outputs: torch.Tensor, real_outputs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The relativistic generator term, which also reads the real scores."""
        return strategy.compute_generator_loss(fake_outputs, real_outputs_d=real_outputs)

    return d_loss, (g_loss_relativistic if isinstance(strategy, RALSGANLoss) else g_loss)


def shared_gan_loss(name: str) -> AdversarialLossStrategy:
    """The shared instance of a registered adversarial loss, typed by its interface."""
    return cast("AdversarialLossStrategy", shared_loss(name))

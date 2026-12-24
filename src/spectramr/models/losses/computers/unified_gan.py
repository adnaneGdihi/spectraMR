"""Unified GAN Loss Computer - SSOT Implementation.

This is a fresh refactored GAN loss computer that inherits from BaseLossComputer
and implements the unified LossOutput pattern.

Benefits over legacy version:
- Cleaner abstraction
- Standardized LossOutput format
- Reusable across all training strategies
- Better separation of concerns
"""

import logging
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.core.metrics.diagnostic_columns import D_ACC_COLUMN, GP_NORM_COLUMN
from spectramr.core.step0_probe import report_weighted_terms
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.computers.base import (
    DEFAULT_LOSS_DEVICE,
    NONFINITE_SUBSTITUTIONS_KEY,
    BaseLossComputer,
    LossOutput,
)
from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
    _call_safe_loss,
    _director_adversarial,
)
from spectramr.models.losses.critic_diagnostics import critic_accuracy, critic_decision_threshold
from spectramr.models.losses.critic_domain import resolve_conversion, to_critic_input
from spectramr.models.losses.critic_domain_config import (
    critic_accepts_complex,
    critic_input_domain,
    loss_output_domain,
)
from spectramr.models.losses.weights import (
    canonical_loss_name,
    lambda_schema_default,
    resolve_loss_weight,
)

logger = logging.getLogger(__name__)


# Names of registered losses whose ``forward`` does NOT take ``(pred, target)``
# as the first two positional arguments — they are routed through dedicated
# computers / strategy code paths and must never reach the generic dynamic-loss
# dispatcher (where they'd be silently miscalled with garbage tensors).
# Keep this in sync with `_NON_PRED_TARGET_LOSS_NAMES` in
# ``unified_vae.py``; both lists block the same registered losses.
_NON_PRED_TARGET_LOSS_NAMES = frozenset(
    {
        "kl",
        "kl_divergence",
        "vq_kl",
        "beta_tc_vae",
        "BetaTCVAELoss",
        "vq",
        "VQLoss",
        "latent_vq",
        "vqgan",
        "VQGANLoss",
        # PDE / coords / flow / single-input losses with non-(pred,target) signatures
        "helmholtz_pde",
        "smoothness_loss",
        "flow_smoothness",
        "smooth_loss",
        "latent_regularization",
        "LatentRegularizationLoss",
        "modality_swap",
        "ModalitySwapLoss",
    }
)


#: ``gan_loss_library`` returns loss dicts whose entries are ALREADY multiplied by
#: their lambdas (``lambda_adv``, ``lambda_gp``, ``lambda_l1``, ``lambda_perceptual``,
#: ...) and which carry their own authoritative sum under these keys.
#:
#: Handing such a dict to ``_stack_components`` was wrong twice over. It asked
#: ``resolve_loss_weight`` for weights for names like ``d_loss_real`` /
#: ``g_adv_loss`` that are declared nowhere and have no ``lambda_<name>`` schema
#: field, so it refused to invent one and RAISED. And had weights existed, the
#: total would have summed the sub-terms *and* the pre-computed total sitting
#: beside them -- every term counted twice.
_LIBRARY_TOTAL_KEYS = ("g_total_loss", "d_total_loss")

#: Terms with one owner other than the dynamic ``losses_dict`` loop: this computer's
#: slots, and the critic terms the adversarial library or the critic step computes.
_BUILTIN_SLOTS = frozenset(
    {
        "reconstruction",
        "l1",
        "perceptual",
        "adversarial",
        "gradient_penalty",
        "feature_matching",
        "r1",
        "r1_penalty",
        "r1_regularization",
    }
)


def _is_builtin_slot(name: str) -> bool:
    """Whether ``name`` (in any alias spelling) has an owner outside the dynamic loop."""
    return name in _BUILTIN_SLOTS or canonical_loss_name(name) in _BUILTIN_SLOTS


def _absorb_preweighted(
    result: dict[str, torch.Tensor], components: dict[str, Any]
) -> tuple[torch.Tensor | None, set[str]]:
    """Record a pre-weighted library loss dict; return ``(total, its keys)``.

    Every entry lands in ``components`` so it still reaches logs and metrics.
    None of them may be re-weighted, so the caller excludes the returned key set
    from whatever it stacks and adds the returned total once.
    """
    components.update(result)
    total = next((result[k] for k in _LIBRARY_TOTAL_KEYS if k in result), None)
    if total is None:
        # No authoritative sum offered — add the pre-weighted sub-terms at 1.0.
        total = _sum_tensors(result.values())
    return total, set(result)


def _sum_tensors(values: "Iterable[torch.Tensor]") -> torch.Tensor | None:
    """Sum an iterable of tensors, or return ``None`` if it is empty."""
    total: torch.Tensor | None = None
    for value in values:
        total = value if total is None else total + value
    return total


def _fold_adversarial(
    g_adv: "dict[str, torch.Tensor] | torch.Tensor",
    lambda_adv: float,
    components: dict[str, Any],
) -> tuple[torch.Tensor | None, set[str]]:
    """Fold a GENERATOR adversarial result into ``components``, pre-weighted.

    Two return shapes arrive here and both must leave ``components`` holding
    values that are already scaled, so that neither is re-weighted downstream:

    * ``CompositeGANLoss`` / ``CompositeLoss`` return a **dict** whose entries
      ``gan_loss_library`` has already multiplied by their lambdas, carrying
      their own authoritative sum -- absorbed by :func:`_absorb_preweighted`.
    * ``StandardGANLoss``, ``LSGANLoss``, ``RALSGANLoss``, ``WGANLoss`` and
      ``HingeLoss`` -- five of the seven concrete strategies -- return a bare
      **tensor** that still owes ``lambda_adv``. It is applied here, once.

    Returns:
        ``(total, keys)`` -- the caller excludes ``keys`` from whatever it
        stacks and adds ``total`` exactly once. ``total`` is ``None`` only when
        an empty dict was folded.
    """
    if isinstance(g_adv, dict):
        return _absorb_preweighted(g_adv, components)
    components["adversarial"] = g_adv * lambda_adv
    return components["adversarial"], {"adversarial"}


class UnifiedGANLossComputer(BaseLossComputer):
    """Unified GAN loss computer implementing SSOT pattern.

    Computes generator and discriminator losses in standardized format.
    """

    #: Stamped by the two generator-side entry points. The count is the computer's running
    #: total, so skips on the discriminator pass are in it without a second ``d_`` column.
    stamped_component_keys: ClassVar[frozenset[str]] = frozenset({NONFINITE_SUBSTITUTIONS_KEY})

    # The critic-domain seam (#1920/#1921). Resolved ONCE by
    # ``_resolve_critic_seam``, which ``_initialize_losses`` calls first thing
    # and ``BaseLossComputer.__init__`` calls unconditionally -- never per step
    # (non-negotiable 9). ``_resolve_critic_seam`` is the ONLY writer.
    #
    # These live on the CLASS, not in ``__init__``, because this computer is an
    # ``nn.Module``: its ``__getattr__`` raises for a missing attribute, so a
    # bare ``object.__new__`` shell -- the construction four existing unit tests
    # use to exercise one method in isolation -- would ``AttributeError`` inside
    # ``_to_critic`` instead of running the arithmetic under test. The class
    # default is the identity behaviour (no conversion), which is safe because
    # every real construction path resolves the seam; that guarantee is asserted
    # by ``test_the_production_path_resolves_the_seam`` rather than inferred
    # here (non-negotiable 18).
    _critic_from_domain: str | None = None
    _critic_to_domain: Any = None
    _critic_takes_complex: bool = False
    _critic_conversion: str | None = None
    #: False on a shell that never ran ``__init__``; the test above is what
    #: makes that distinguishable from "resolved, nothing to convert".
    _critic_seam_resolved: bool = False
    #: The one slot that computes the pixel L1; both slots run the same ``l1`` module.
    _pixel_l1_slot: str = "reconstruction"
    #: Critic-accuracy threshold of the adversarial family (``critic_diagnostics``); ``None``
    #: where accuracy is undefined. Resolved once in ``_initialize_losses``.
    _critic_threshold: float | None = None

    def __init__(
        self,
        config: Any,
        device: torch.device = DEFAULT_LOSS_DEVICE,
        losses: Mapping[str, nn.Module | None] | None = None,
    ):
        """Initialize GAN loss computer.

        Args:
            config: Configuration with GAN loss settings
            device: Compute device
            losses: The director's loss modules (``env.losses``); required with a config
        """
        # Duck-typed: the GAN loss library object exposing ``compute_*_loss``.
        self.adversarial_loss_fn: Any = None
        self.reconstruction_loss_fn: nn.Module | None = None
        self.l1_loss_fn: nn.Module | None = None
        self.perceptual_loss_fn: nn.Module | None = None
        self.r1_regularizer: nn.Module | None = None

        super().__init__(config, device, losses)

    def _initialize_losses(self) -> None:
        """Take the loss modules from the director's stack; no config is the test fallback."""
        self._resolve_critic_seam()

        if self.config is not None:
            losses = self._director_losses()
            # The umbrella L1 trains only when ``lambda_reconstruction`` is declared.
            self.reconstruction_loss_fn = losses.get("l1", nn.L1Loss())
            self.l1_loss_fn = losses.get("l1", nn.L1Loss())
            self._pixel_l1_slot = self._resolve_pixel_l1_slot()
            self.adversarial_loss_fn = _director_adversarial(self)
            self._critic_threshold = critic_decision_threshold(self.adversarial_loss_fn)
            # The builder keys a module by its declared spelling (``content``, ``vgg``).
            self.perceptual_loss_fn = next(
                (fn for key, fn in losses.items() if canonical_loss_name(key) == "perceptual"),
                None,
            )
            self.r1_regularizer = self._build_r1_regularizer()
            return

        # No config supplied (direct construction in a test/script) — the ONLY
        # sanctioned minimal fallback.
        self.reconstruction_loss_fn = nn.L1Loss()
        self.perceptual_loss_fn = None
        self.adversarial_loss_fn = None
        self.r1_regularizer = None

    def _resolve_pixel_l1_slot(self) -> str:
        """``l1`` when the arm declares an ``l1`` term, else the umbrella ``reconstruction``.

        The two slots run one module, so computing both trained L1 at the sum of their
        weights. Beside an ``l1`` declaration, ``lambda_reconstruction`` must agree with it
        or sit at its schema default (what a materialised config writes); otherwise raise.
        """
        table = self._weight_table
        l1 = table.get("l1")
        if l1 is None:
            return "reconstruction"
        recon = table.get("reconstruction")
        if recon is not None and recon.weight > 0:
            default = lambda_schema_default("reconstruction", "lambda_reconstruction")
            if recon.weight not in (l1.weight, default):
                raise ConfigurationError(
                    f"{recon.source} = {recon.weight} and {l1.source} = {l1.weight} both "
                    "weight the same pixel L1 in the GAN computer, which counts it once. "
                    "Keep one declaration, or make the two agree."
                )
        return "l1"

    def _build_r1_regularizer(self) -> nn.Module | None:
        """The R1 module when the config requests an active penalty, else ``None``.

        Built here rather than by ``LossBuilder``: R1 takes ``(critic, real)``, so in the
        builder's ``(pred, target)`` dictionary it could only return zero. It is unweighted;
        the weight table applies ``lambda_r1`` once, at the stack.
        """
        from spectramr.models.losses.build_set import r1_request_sources
        from spectramr.models.losses.gan_loss_library import R1RegularizationLoss

        losses = getattr(self.config, "losses", None)
        if not hasattr(losses, "model_fields_set"):
            return None
        sources = r1_request_sources(losses)
        if not sources:
            return None
        if not bool(self._resolve_gan_loss_setting("enable_r1", False)):
            raise ConfigurationError(
                f"R1 is requested ({', '.join(sources)}) but losses.gan.enable_r1 is not "
                "true, so the penalty would never fire. Set losses.gan.enable_r1: true, or "
                "remove losses.gan.lambda_r1."
            )
        return R1RegularizationLoss(weight=1.0)

    def _resolve_critic_seam(self) -> None:
        """Resolve the generator/critic domain pair ONCE, at build time.

        #1920 declared where each critic scores; #1921 makes this computer honour
        it. Three registry/config reads per training step would be a hot-loop
        cost for a value that cannot change after the config is frozen
        (non-negotiable 1), so they are done here (non-negotiable 9).

        ``resolve_conversion`` RAISES when the two sides are declared, differ,
        and have no Fourier relationship (an ``image`` generator against a
        ``latent`` critic). Resolving at build time means that arm fails while
        the computer is being constructed rather than on training step 1.
        """
        self._critic_from_domain = None
        self._critic_to_domain = None
        self._critic_takes_complex = False
        self._critic_conversion = None
        # Set here, not at the end: reaching this method IS the resolution, and
        # the config-less early return below is a resolved state too.
        self._critic_seam_resolved = True
        if self.config is None:
            return
        self._critic_from_domain = loss_output_domain(self.config)
        self._critic_to_domain = critic_input_domain(self.config)
        self._critic_conversion = resolve_conversion(
            self._critic_from_domain, self._critic_to_domain
        )
        if self._critic_conversion is not None:
            self._critic_takes_complex = critic_accepts_complex(self.config)

    def _to_critic(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` rendered in the domain the critic declared it scores in.

        **Returns the SAME OBJECT when no conversion is owed.** That identity is
        the guarantee that this seam is a byte-for-byte no-op on every arm in the
        corpus: all 23 critic-bearing ``inprogress`` arms are same-side after
        #1920 (22 image/image, one kspace/kspace), so ``_critic_conversion`` is
        ``None`` for every one of them and this method is ``return x``.

        The short-circuit is deliberate rather than delegating unconditionally to
        ``to_critic_input``: that helper also interleaves a complex tensor into
        2C when the critic does not accept complex, which is correct where a
        conversion happens but would be a NUMBER CHANGE on a same-side arm that
        feeds a complex tensor today. ``diffusion.py`` takes the same
        short-circuit for the same reason -- ``_critic_for_domain`` returns the
        bare critic, unwrapped, when ``resolve_conversion`` is ``None``.

        Call this at every site that feeds the CRITIC, and at no site that feeds
        a reconstruction loss. The two are not distinguishable by parameter name:
        ``CompositeGANLoss.compute_generator_loss`` and
        ``compute_discriminator_loss`` both take ``real_images``/``fake_images``,
        but the first spends them on L1/perceptual/SSIM/LPIPS in IMAGE space
        while the second spends them only on the gradient penalty's own critic
        call. Converting both would silently move the reconstruction loss into
        k-space -- invisible on all 23 same-side arms, wrong on a mismatched one.
        """
        if self._critic_conversion is None:
            return x
        return to_critic_input(
            x,
            from_domain=self._critic_from_domain,
            to_domain=self._critic_to_domain,
            takes_complex=self._critic_takes_complex,
        )

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """The generator objective; :meth:`compute_generator_loss` is its one owner.

        ``discriminator`` and ``critic_cond`` arrive in ``**kwargs``. The critic is scored
        WITH gradient, so a strategy that trains on ``compute().total`` (domain adaptation)
        receives the adversarial gradient. The discriminator objective is not computed here:
        it has its own step and its own call to :meth:`compute_discriminator_loss`.
        """
        if "discriminator_outputs" in kwargs:
            raise ValueError(
                "discriminator_outputs= is not accepted: this computer scores the critic "
                "itself, in the domain the critic declares (#1921). Pass discriminator=."
            )
        discriminator = kwargs.pop("discriminator", None)
        critic_cond = kwargs.pop("critic_cond", None)
        return self.compute_generator_loss(
            pred=pred,
            target=target,
            discriminator=discriminator,
            epoch=epoch,
            iteration=iteration,
            losses_dict=losses_dict,
            critic_cond=critic_cond,
            **kwargs,
        )

    def _declared_weight(self, name: str, iteration: int) -> float:
        """``name``'s weight when the arm declares it, else ``0.0`` (#2280).

        Config-less construction keeps the sanctioned minimal stack: the umbrella L1 at its
        schema default, nothing else.
        """
        if self.config is None:
            if name != "reconstruction":
                return 0.0
            return self._get_loss_weight(name, iteration=iteration)
        return resolve_loss_weight(
            self._weight_table,
            name,
            scheduled=getattr(self, "scheduled_weights", None),
            iteration=iteration,
            declared_only=True,
        )

    def compute_generator_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        discriminator: nn.Module | None = None,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        critic_cond: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """The generator objective: every declared term once, at its declared weight.

        Owners: this computer's slots for the pixel L1 (``l1`` when declared, else the
        umbrella ``reconstruction``; never both) and ``perceptual``; the adversarial library for the
        critic terms (``g_adv_loss``, feature matching), called with
        ``adversarial_only=True``; the ``losses_dict`` loop for every other declared term.
        An undeclared term never trains.

        Args:
            pred: Generated images (generator domain; never converted for the losses).
            target: Real images.
            discriminator: The critic, scored with gradient; ``None`` skips the
                adversarial term.
            epoch: Current epoch.
            iteration: Current iteration (warm-up gate and schedules).
            losses_dict: The declared loss modules (``env.losses``).
            critic_cond: Conditioning forwarded to every critic call (#1931);
                ``None``/``{}`` is the unconditioned call.
            **kwargs: Forwarded to signature-aware dynamic losses (smaps, mask, ...).

        Returns:
            LossOutput with generator components only.

        Raises:
            RuntimeError: a declared dynamic loss failed; the message names it.
        """
        device = target.device
        components: dict[str, Any] = {}
        weights: dict[str, float] = {}
        # The adversarial library's own pre-weighted total, and the keys it owns.
        library_total: torch.Tensor | None = None
        preweighted: set[str] = set()

        # Generator-space slots: never routed through ``_to_critic``.
        pixel_l1_fn = (
            self.l1_loss_fn if self._pixel_l1_slot == "l1" else self.reconstruction_loss_fn
        )
        slots = (
            (self._pixel_l1_slot, pixel_l1_fn),
            ("perceptual", self.perceptual_loss_fn),
        )
        for name, loss_fn in slots:
            weight = self._declared_weight(name, iteration)
            if weight <= 0:
                continue
            if loss_fn is None:
                raise RuntimeError(
                    f"[unified_gan] loss {name!r} is declared at weight {weight} but no "
                    "module was built for it."
                )
            value = loss_fn(pred, target)
            components[name] = value[0] if isinstance(value, tuple) else value
            weights[name] = weight

        lambda_adv = self._get_loss_weight("adversarial", epoch, iteration=iteration)
        if lambda_adv > 0 and discriminator is not None and self.adversarial_loss_fn is not None:
            cond = dict(critic_cond or {})
            # Domain (#1920) and conditioning (#1931), as on the critic step.
            fake_pred = discriminator(self._to_critic(pred), **cond)
            real_pred = None
            if getattr(self.adversarial_loss_fn, "requires_real_outputs", False) is True:
                # A relativistic loss compares against the real scores; they carry no
                # generator gradient.
                with torch.no_grad():
                    real_pred = discriminator(self._to_critic(target), **cond)
            g_adv = self.adversarial_loss_fn.compute_generator_loss(
                fake_outputs_d=fake_pred,
                real_outputs_d=real_pred,
                # Not converted: these feed no critic call (#1921).
                real_images=target,
                fake_images=pred,
                adversarial_only=True,
            )
            library_total, preweighted = _fold_adversarial(g_adv, lambda_adv, components)

        for loss_name, loss_fn in (losses_dict or {}).items():
            if loss_name in components or _is_builtin_slot(loss_name):
                continue
            if (
                loss_name in _NON_PRED_TARGET_LOSS_NAMES
                or loss_fn.__class__.__name__ in _NON_PRED_TARGET_LOSS_NAMES
            ):
                logger.warning(
                    "[unified_gan] Skipping loss %r (%s) — incompatible signature for "
                    "(pred, target). Route it through a dedicated computer.",
                    loss_name,
                    loss_fn.__class__.__name__,
                )
                continue
            try:
                # ``_call_safe_loss`` filters kwargs by signature (smaps, mask, ...).
                loss_val = _call_safe_loss(loss_fn, pred, target, **kwargs)
            except Exception as exc:
                raise RuntimeError(
                    f"[unified_gan] declared loss {loss_name!r} "
                    f"({loss_fn.__class__.__name__}) failed: {type(exc).__name__}: {exc}"
                ) from exc
            if isinstance(loss_val, torch.Tensor):
                # Raw here; the stack applies the weight once.
                weights[loss_name] = self._get_loss_weight(loss_name, epoch, iteration=iteration)
                components[loss_name] = loss_val

        # Pre-weighted library terms are excluded from the stack and their total added once.
        stackable = {k: v for k, v in components.items() if k not in preweighted}
        total = (
            self._stack_components(stackable, weights=weights, epoch=epoch, iteration=iteration)
            if stackable
            else None
        )
        if library_total is not None:
            report_weighted_terms({"adversarial": (library_total, 1.0)})  # pre-weighted
            total = library_total if total is None else total + library_total
        if total is None:
            total = torch.zeros((), device=device)
        self._nonfinite.report_into(components, like=total)

        return LossOutput(total=total, components=components, metrics={})

    def compute_discriminator_loss(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        discriminator: nn.Module,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        critic_cond: Mapping[str, Any] | None = None,
        critic_step: int | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute discriminator-only loss (for separate D training).

        Args:
            real: Real images
            fake: Generated images
            discriminator: Discriminator model
            epoch: Current epoch
            iteration: Current iteration
            critic_step: Index of this critic update over the run, which the lazy-R1
                cadence counts (``r1_interval`` critic steps, not loop iterations).
                ``None`` uses ``iteration``, which is the same count when the critic
                updates once on every iteration.
            critic_cond: Conditioning forwarded to EVERY call of
                ``discriminator`` in this method -- real, fake and R1 alike
                (#1931). ``None``/``{}`` reproduces the unconditioned call
                byte-for-byte, which is what all but one arm in the corpus
                take. The caller decides whether to build a payload by asking
                the registry whether the configured critic declares
                ``supports_contrast_conditioning``; this method never
                introspects the critic, so a critic that declares the flag and
                cannot accept the kwargs raises on step 1 instead of training a
                whole run unconditioned.

                Real and fake share one payload deliberately: the critic's job
                is to separate them *within* a condition, and giving the two
                sides different labels would let it win by reading the label.
            **kwargs: Additional arguments

        Returns:
            LossOutput with discriminator components only
        """
        device = real.device
        components: dict[str, Any] = {}
        # The adversarial term, already summed, and the keys it owns. See below
        # for why they are not left to ``_stack_components``.
        adversarial_total: torch.Tensor | None = None
        preweighted: set[str] = set()
        # Diagnostics (``critic_diagnostics``), detached and on the device; never stacked.
        metrics: dict[str, torch.Tensor] = {}

        # Adversarial loss (main discriminator loss)
        cond = dict(critic_cond or {})
        if self.adversarial_loss_fn:
            real_pred = discriminator(self._to_critic(real), **cond)
            fake_pred = discriminator(
                self._to_critic(fake.detach()), **cond
            )  # Detach: no G gradient
            if self._critic_threshold is not None:
                acc = critic_accuracy(real_pred, fake_pred, self._critic_threshold)
                if acc is not None:
                    metrics[D_ACC_COLUMN] = acc

            if hasattr(self.adversarial_loss_fn, "compute_discriminator_loss"):
                # ``critic_cond`` travels with ``discriminator`` wherever the
                # discriminator does. This delegation is the third and fourth
                # critic calls of the step -- ``CompositeGANLoss`` scores
                # nothing itself, but its gradient penalty calls the critic on
                # the interpolates, and that call was unconditioned until
                # #1931 half 2. Real, fake, interpolate: one payload, because
                # they are three points of one conditional distribution.
                d_loss_result = self.adversarial_loss_fn.compute_discriminator_loss(
                    real_outputs_d=real_pred,
                    fake_outputs_d=fake_pred,
                    discriminator=discriminator,
                    # CRITIC-space, for the gradient penalty's own critic call.
                    real_images=self._to_critic(real),
                    fake_images=self._to_critic(fake),
                    critic_cond=cond,
                )

                # These sub-terms arrive PRE-WEIGHTED and pre-summed:
                # ``gan_loss_library`` returns ``d_loss_real``/``d_loss_fake``
                # already scaled by ``lambda_adv`` (plus ``gp_loss`` by
                # ``lambda_gp``), AND its own ``d_total_loss`` = their sum.
                #
                # Handing that dict to ``_stack_components`` was wrong twice
                # over. It asked ``resolve_loss_weight`` for a weight for
                # ``d_loss_real``, which is declared nowhere and has no
                # ``lambda_d_loss_real`` schema field, so it refused to invent
                # one and RAISED -- killing every GAN run at its first
                # discriminator step. And had a weight existed, the total would
                # have summed the sub-terms *and* ``d_total_loss`` alongside
                # them: the adversarial term counted twice.
                #
                # Same reasoning the ``r1_penalty`` note below already records
                # for R1: a pre-weighted quantity must land exactly once.
                if isinstance(d_loss_result, dict):
                    if GP_NORM_COLUMN in d_loss_result:
                        d_loss_result = dict(d_loss_result)
                        metrics[GP_NORM_COLUMN] = d_loss_result.pop(GP_NORM_COLUMN)
                    adversarial_total, preweighted = _absorb_preweighted(d_loss_result, components)
                elif isinstance(d_loss_result, tuple):
                    d_real, d_fake = d_loss_result
                    components["d_real"] = d_real
                    components["d_fake"] = d_fake
                    adversarial_total = d_real + d_fake
                    preweighted = {"d_real", "d_fake"}
                else:
                    components["discriminator"] = d_loss_result
                    adversarial_total = d_loss_result
                    preweighted = {"discriminator"}

        # R1 Regularization (discriminator-specific). The regularizer returns the
        # unweighted 0.5||∇D(real)||²; the weight table is the one owner of
        # lambda_r1, so its schedule, ``enabled`` and warm-up gate apply.
        #
        # R1 differentiates D(real) w.r.t. real, so it must score under the SAME
        # conditioning as the adversarial term above -- an unconditioned
        # gradient penalty regularizes a function the critic never computes
        # (#1931). ``critic_cond`` is forwarded rather than swallowed by the
        # regularizer's ``**kwargs``, which is why it is an explicit parameter
        # there.
        weights: dict[str, float] = {}
        r1_step = iteration if critic_step is None else critic_step
        if self.r1_regularizer and self._should_apply_r1(epoch, r1_step):
            r1 = self.r1_regularizer(discriminator, self._to_critic(real), critic_cond=cond)
            components["r1_penalty"] = r1
            if bool(self._resolve_gan_loss_setting("r1_lazy_scaling", False)):
                # Lazy regularisation: the firing step carries the skipped steps' share.
                weights["r1_penalty"] = self._get_loss_weight(
                    "r1_penalty", epoch=epoch, iteration=iteration
                ) * int(self._resolve_gan_loss_setting("r1_interval", 1))

        # Total discriminator loss.
        #
        # Built from the pre-weighted adversarial total plus anything else in
        # ``components`` that DOES have a resolvable weight (``r1_penalty``).
        # The adversarial sub-terms are excluded from the stack because they are
        # already inside ``adversarial_total``; leaving them in would count the
        # adversarial objective twice.
        stackable = {k: v for k, v in components.items() if k not in preweighted}
        total = (
            self._stack_components(stackable, weights=weights, epoch=epoch, iteration=iteration)
            if stackable
            else None
        )
        if adversarial_total is not None:
            report_weighted_terms({"discriminator": (adversarial_total, 1.0)})  # pre-weighted
            total = adversarial_total if total is None else total + adversarial_total
        if total is None:
            total = torch.zeros((), device=device)

        return LossOutput(total=total, components=components, metrics=metrics)

    def _resolve_gan_loss_setting(self, name: str, default: Any) -> Any:
        """Read ``losses.gan.<name>`` from the nested SSOT config.

        The GAN/R1 knobs live under ``losses.gan`` — NOT at the
        ``TrainingSettings`` top level — so a top-level ``getattr`` /
        ``hasattr`` is always a miss.
        """
        losses = getattr(self.config, "losses", None)
        gan = getattr(losses, "gan", None) if losses is not None else None
        value = getattr(gan, name, None) if gan is not None else None
        return value if value is not None else default

    def _should_apply_r1(self, epoch: int, iteration: int) -> bool:
        """Check if R1 regularization should apply at critic step ``iteration``.

        The R1 knobs live at ``losses.gan.{enable_r1,r1_interval}``. The
        pre-fix gate did ``hasattr(self.config, "r1_interval")`` on the full
        ``TrainingSettings``, which is always False, so R1 silently never fired
        (CLAUDE.md pitfall #15: advertised-but-unread knob).
        """
        if not bool(self._resolve_gan_loss_setting("enable_r1", False)):
            return False

        interval = int(self._resolve_gan_loss_setting("r1_interval", 0))
        if interval <= 0:
            return False

        if iteration > 0:
            return (iteration % interval) == 0
        return epoch >= 0 and (epoch % interval) == 0

    def validate_config(self) -> None:
        """Validate configuration has required attributes."""
        required_attrs: list[str] = []

        for attr in required_attrs:
            if not hasattr(self.config, attr):
                raise ValueError(f"Config missing required attribute: {attr}")


__all__ = [
    "UnifiedGANLossComputer",
]

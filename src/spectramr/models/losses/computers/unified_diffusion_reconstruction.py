"""Unified Diffusion Loss Computer - SSOT Implementation.

Handles diffusion-specific loss computation including:
- Diffusion process losses (score matching, noise prediction)
- Optional reconstruction loss
- Optional adversarial loss
- Weighting and scheduling
"""

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.core.coil_map_names import kwargs_accepted_by
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.answers import absent_answers
from spectramr.models.losses.computers.base import (
    DEFAULT_LOSS_DEVICE,
    NONFINITE_SUBSTITUTIONS_KEY,
    BaseLossComputer,
    LossOutput,
    NonFiniteSubstitutionCounter,
)
from spectramr.models.losses.weights import (
    canonical_loss_name,
    lambda_schema_default,
    resolve_loss_weight,
)

logger = logging.getLogger(__name__)

# Owned by the GAN strategy (discriminator context); the computer never evaluates them,
# and the loss-ownership witness reads this set to report them dropped.
ADVERSARIAL_REGULARIZATION_LOSSES = frozenset({"gradient_penalty", "r1", "r1_regularization"})


# Standard keys produced by diffusion / cold-diffusion / VAE generators
# whose forward() returns a dict instead of a single tensor. Probed in
# this order: the first key whose value is a tensor wins.
_PRED_DICT_KEYS = (
    "pred",
    "prediction",
    "predictions",
    "image",
    "image_out",
    "output",
    "out",
    "x",
    "x0",
    "x_0",
    "x_pred",
    "x_hat",
    "x_recon",
    "sample",
    "samples",
    "reconstruction",
    "denoised",
    "target",  # the target side's canonical key
)


def _unwrap_tensor_arg(name: str, value: Any) -> Any:
    """Coerce a model output / target into a Tensor.

    Some generators (latent diffusion, cold diffusion, multi-head VAEs)
    return a ``dict`` of outputs (e.g. ``{"pred": ..., "aux": ...}``).
    The loss layer expects a single tensor — we unwrap the dict by
    picking the first known-prediction key, and raise when no probed key
    holds a tensor. Tuples / lists are unwrapped to their first
    element. Anything else is returned unchanged so the downstream
    ``isinstance`` check still flags it.

    Args:
        name: Identifier used in error messages (e.g. ``"pred"`` /
            ``"target"``).
        value: Candidate tensor, dict, tuple, list, or other.

    Returns:
        A ``torch.Tensor`` if one can be located; otherwise the
        original ``value``.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        for key in _PRED_DICT_KEYS:
            if key in value and isinstance(value[key], torch.Tensor):
                found: torch.Tensor = value[key]
                return found
        raise TypeError(
            f"[loss] {name} arrived as dict with no known prediction key "
            f"(keys={list(value.keys())[:8]}). A tissue-parameter or multi-head output "
            "must be rendered or unwrapped by its strategy before the loss computer; "
            f"probed keys: {_PRED_DICT_KEYS}."
        )
    if isinstance(value, (tuple, list)) and value:
        return _unwrap_tensor_arg(name, value[0])
    return value


def _call_safe_loss(loss_fn: Any, pred: Any, target: Any, **kwargs: Any) -> Any:
    """Invoke ``loss_fn`` with the kwargs its signature accepts, coil maps reconciled.

    The filter is ``kwargs_accepted_by``, shared with ``DifferentiableFourierBridge``:
    a bridged term sits behind a ``**kwargs`` wrapper, so the hop that narrows its
    kwargs is the bridge, and a filter that reconciled here alone never reached it.
    """
    pred = _unwrap_tensor_arg("pred", pred)
    target = _unwrap_tensor_arg("target", target)
    return loss_fn(pred, target, **kwargs_accepted_by(loss_fn, kwargs))


def _get_config_value(obj: Any, path: str, default: Any = None) -> Any:
    """Nested config value at ``path``; ``default`` only when a segment is absent, never on error."""
    current = obj
    for part in path.split("."):
        if hasattr(current, part):
            current = getattr(current, part)
        elif isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return current


def _director_adversarial(computer: BaseLossComputer) -> Any:
    """The director's ``adversarial`` module; raise when the arm switches the term on without it.

    ``lambda_adv`` defaults to 1.0, so the weight alone says nothing: the term is on only
    with ``losses.gan.enable_adversarial`` and a positive weight.
    """
    module = computer._director_losses().get("adversarial")
    adv = computer._weight_table.get("adversarial")
    gan_cfg = getattr(getattr(computer.config, "losses", None), "gan", None)
    switched_on = (
        getattr(gan_cfg, "enable_adversarial", False) is True
        and adv is not None
        and adv.enabled
        and adv.weight > 0
    )
    if module is None and switched_on:
        raise ConfigurationError(
            "losses.gan.enable_adversarial is on with a positive adversarial weight, but the "
            "run's loss stack (env.losses) holds no 'adversarial' module."
        )
    return module


def _builder_recon_modules(losses_dict: Mapping[str, Any] | None) -> dict[str, Any]:
    """``{"l1"|"l2": module}`` for the reconstruction terms the LossBuilder built."""
    if not losses_dict:
        return {}
    found: dict[str, Any] = {}
    for name, fn in losses_dict.items():
        canonical = canonical_loss_name(name)
        if canonical in ("l1", "l2"):
            found[canonical] = fn
    return found


def _complex_safe_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    counter: NonFiniteSubstitutionCounter | None = None,
) -> torch.Tensor:
    """Compute MSE loss safely handling complex tensors.

    A non-finite result is replaced by ``nan_to_num`` and, when ``counter`` is
    given, counted on device (see :class:`NonFiniteSubstitutionCounter`).

    Handles:
    - One or both tensors being complex
    - Shape mismatches by reshaping
    - Complex/real conversions
    - Dict / tuple model outputs (via ``_unwrap_tensor_arg``)
    """
    pred = _unwrap_tensor_arg("pred", pred)
    target = _unwrap_tensor_arg("target", target)
    pred_is_complex = torch.is_complex(pred)
    target_is_complex = torch.is_complex(target)

    # If one is complex and other is real, need special handling
    if pred_is_complex != target_is_complex:
        logger.debug(
            f"[MSE Loss] Complex/Real mismatch: pred_complex={pred_is_complex}, "
            f"target_complex={target_is_complex}. Converting both to magnitude."
        )
        if pred_is_complex:
            pred = pred.abs()
        if target_is_complex:
            target = target.abs()
    else:
        # Both same type - use view_as_real if complex
        if pred_is_complex:
            pred = torch.view_as_real(pred)
        if target_is_complex:
            target = torch.view_as_real(target)

    # Final shape check
    if pred.shape != target.shape:
        logger.warning(
            f"[MSE Loss] Shape mismatch after conversion: pred={pred.shape}, target={target.shape}. "
            f"Elements: pred={pred.numel()}, target={target.numel()}"
        )

        # Try to reshape target to match pred if they have same number of elements
        if pred.numel() == target.numel() and pred.shape != target.shape:
            logger.warning(f"[MSE Loss] Reshaping target from {target.shape} to {pred.shape}")
            target = target.reshape(pred.shape)
        elif (
            pred.ndim >= 4
            and target.ndim >= 4
            and pred.shape[0] == target.shape[0]
            and pred.shape[1] == target.shape[1]
            and pred.shape[2:] != target.shape[2:]
        ):
            # Spatial dimension mismatch (e.g., different H×W from n_downsample
            # asymmetry).  Interpolate pred to match target spatial dims.
            logger.warning(
                f"[MSE Loss] Spatial interpolation: pred {pred.shape} → target spatial {target.shape[2:]}"
            )
            pred = torch.nn.functional.interpolate(
                pred.float(),
                size=target.shape[2:],
                mode="bilinear" if pred.ndim == 4 else "trilinear",
                align_corners=False,
            )
        elif pred.numel() != target.numel():
            raise RuntimeError(
                f"[MSE Loss] Cannot reconcile shapes: pred={pred.shape} ({pred.numel()} elements) vs "
                f"target={target.shape} ({target.numel()} elements)"
            )

    loss = torch.nn.functional.mse_loss(pred, target)
    # Unconditional: nan_to_num is the identity on a finite loss, so the value and
    # gradient match the old ``if isnan/isinf`` branch without its per-step host
    # read (#2546). Whether to substitute at all is #2281's decision; ``counter``
    # is what keeps the substitution visible.
    if counter is not None:
        counter.observe(loss)
    return torch.nan_to_num(loss, nan=0.0, posinf=1e4, neginf=-1e4)


def _complex_safe_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    counter: NonFiniteSubstitutionCounter | None = None,
) -> torch.Tensor:
    """Compute L1 loss safely handling complex tensors.

    A non-finite result is replaced by ``nan_to_num`` and, when ``counter`` is
    given, counted on device (see :class:`NonFiniteSubstitutionCounter`).

    Handles:
    - One or both tensors being complex
    - Shape mismatches by reshaping
    - Complex/real conversions
    - Dict / tuple model outputs (via ``_unwrap_tensor_arg``)
    """
    pred = _unwrap_tensor_arg("pred", pred)
    target = _unwrap_tensor_arg("target", target)
    pred_is_complex = torch.is_complex(pred)
    target_is_complex = torch.is_complex(target)

    # If one is complex and other is real, need special handling
    if pred_is_complex != target_is_complex:
        logger.debug(
            f"[L1 Loss] Complex/Real mismatch: pred_complex={pred_is_complex}, "
            f"target_complex={target_is_complex}. Converting both to magnitude."
        )
        if pred_is_complex:
            pred = pred.abs()
        if target_is_complex:
            target = target.abs()
    else:
        # Both same type - use view_as_real if complex
        if pred_is_complex:
            pred = torch.view_as_real(pred)
        if target_is_complex:
            target = torch.view_as_real(target)

    # Final shape check
    if pred.shape != target.shape:
        logger.warning(
            f"[L1 Loss] Shape mismatch after conversion: pred={pred.shape}, target={target.shape}. "
            f"Elements: pred={pred.numel()}, target={target.numel()}"
        )

        # Try to reshape target to match pred if they have same number of elements
        if pred.numel() == target.numel() and pred.shape != target.shape:
            logger.warning(f"[L1 Loss] Reshaping target from {target.shape} to {pred.shape}")
            target = target.reshape(pred.shape)
        elif (
            pred.ndim >= 4
            and target.ndim >= 4
            and pred.shape[0] == target.shape[0]
            and pred.shape[1] == target.shape[1]
            and pred.shape[2:] != target.shape[2:]
        ):
            # Spatial dimension mismatch — interpolate pred to target spatial dims
            logger.warning(
                f"[L1 Loss] Spatial interpolation: pred {pred.shape} → target spatial {target.shape[2:]}"
            )
            pred = torch.nn.functional.interpolate(
                pred.float(),
                size=target.shape[2:],
                mode="bilinear" if pred.ndim == 4 else "trilinear",
                align_corners=False,
            )
        elif pred.numel() != target.numel():
            raise RuntimeError(
                f"[L1 Loss] Cannot reconcile shapes: pred={pred.shape} ({pred.numel()} elements) vs "
                f"target={target.shape} ({target.numel()} elements)"
            )

    loss = torch.nn.functional.l1_loss(pred, target)
    # Unconditional: nan_to_num is the identity on a finite loss, so the value and
    # gradient match the old ``if isnan/isinf`` branch without its per-step host
    # read (#2546). Whether to substitute at all is #2281's decision; ``counter``
    # is what keeps the substitution visible.
    if counter is not None:
        counter.observe(loss)
    return torch.nan_to_num(loss, nan=0.0, posinf=1e4, neginf=-1e4)


class UnifiedDiffusionLossComputer(BaseLossComputer):
    """Unified diffusion loss computer implementing SSOT pattern.

    Supports multiple diffusion variants:
    - Score matching (predict score)
    - Noise prediction (predict noise)
    - Velocity prediction (predict velocity)
    """

    stamped_component_keys: ClassVar[frozenset[str]] = frozenset({NONFINITE_SUBSTITUTIONS_KEY})

    def __init__(
        self,
        config: Any,
        device: torch.device = DEFAULT_LOSS_DEVICE,
        losses: Mapping[str, torch.nn.Module | None] | None = None,
    ):
        """Initialize diffusion loss computer.

        Args:
            config: Configuration with diffusion settings
            device: Compute device
            losses: The director's loss modules (``env.losses``); read for the GAN term
        """
        self.diffusion_loss_fn: torch.nn.Module | None = None
        self.reconstruction_loss_fn: torch.nn.Module | None = None
        # Duck-typed: the GAN loss library object exposing ``compute_generator_loss``.
        self.adversarial_loss_fn: Any = None
        self.discriminator: torch.nn.Module | None = None
        # Registry name of the loss `_initialize_losses` auto-wired into the
        # `reconstruction` slot (None when it was injected externally). Lets
        # `compute()` skip the slot when the SAME term arrives via losses_dict
        # — otherwise complex_l1 is computed twice (once as `reconstruction`
        # at weight 1.0, once as `complex_l1` at its configured lambda).
        self._recon_fallback_name: str | None = None
        super().__init__(config, device, losses)

    def _initialize_losses(self) -> None:
        """Initialize loss functions from config; a build error propagates (non-negotiable 3)."""
        from spectramr.models.losses.registry import create_loss

        # Only a declared term is wired: ``lambda_l1``'s schema default is 10.0 (#2280).
        for name in ("complex_l1", "l1"):
            spec = self._weight_table.get(name)
            declared = spec is not None and spec.enabled and spec.weight > 0
            if self.reconstruction_loss_fn is None and declared:
                self._check_reconstruction_agrees(spec)
                self.reconstruction_loss_fn = create_loss(name).to(self.device)
                self._recon_fallback_name = name

        # The director's GAN module (#1669), read only for an arm that switches the term on.
        adv = self._weight_table.get("adversarial")
        losses_cfg = self.config.losses
        gan_cfg = losses_cfg.gan if losses_cfg is not None else None
        if (
            self.adversarial_loss_fn is None
            and getattr(gan_cfg, "enable_adversarial", False) is True
            and adv is not None
            and adv.enabled
            and adv.weight > 0
        ):
            self.adversarial_loss_fn = _director_adversarial(self)

    def _check_reconstruction_agrees(self, spec: Any) -> None:
        """The slot trains at ``spec``'s weight, so a disagreeing ``lambda_reconstruction`` raises."""
        recon = self._weight_table.get("reconstruction")
        if recon is None or recon.weight <= 0:
            return
        default = lambda_schema_default("reconstruction", "lambda_reconstruction")
        if recon.weight not in (spec.weight, default):
            raise ConfigurationError(
                f"{recon.source} = {recon.weight} and {spec.source} = {spec.weight} both "
                "weight the diffusion computer's one pixel-fidelity slot, which trains at "
                f"the {spec.name} weight. Keep one declaration, or make the two agree."
            )

    def _resolve_diffusion_weight(self) -> float:
        """Resolve the main diffusion-loss weight through its owning knobs.

        The base ``_get_loss_weight("diffusion")`` only knows
        ``losses.<section>.lambda_diffusion`` and falls through to a 1.0
        default — which silently ran a full-k-space MSE at weight 1.0 on
        every cold-diffusion arm even when the YAML declared
        ``training.diffusion.lambda_mse: 0.0`` (an advertised-but-unread
        knob, pitfall #15). Precedence:

        1. a scheduled override (LossScheduleController seam),
        2. explicit ``lambda_diffusion`` in a losses section,
        3. ``losses.diffusion.lambda_mse`` (DiffusionLossesConfig),
        4. ``training.diffusion.lambda_mse`` (the training-SSOT knob),
        5. the historical 1.0 default.

        Both schema ``lambda_mse`` fields default to 1.0, so arms that never
        set the knob keep the exact legacy behaviour.
        """
        override = self._scheduled_override("diffusion")
        if override is not None:
            return override
        for path in (
            "losses.reconstruction.lambda_diffusion",
            "losses.diffusion.lambda_diffusion",
            "losses.diffusion.lambda_mse",
            "training.diffusion.lambda_mse",
        ):
            val = _get_config_value(self.config, path, None)
            if val is not None:
                return float(val)
        return 1.0

    def _get_loss_weight(
        self, loss_name: str, epoch: int = 0, *, iteration: int, **kwargs: Any
    ) -> float:
        """Route the ``diffusion`` term through its dedicated resolver.

        The gate in ``compute()`` and the weighting in ``_stack_components``
        both call this method, so the ``lambda_mse`` wiring applies to each
        exactly once and they can never disagree.
        """
        if loss_name == "diffusion":
            return self._resolve_diffusion_weight()
        return super()._get_loss_weight(loss_name, epoch=epoch, iteration=iteration, **kwargs)

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        critic_cond: "Mapping[str, Any] | None" = None,
        diffusion_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_components: Mapping[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute diffusion training losses.

        Args:
            pred: Model prediction (noise/score/velocity)
            target: Target (noise/score/velocity)
            epoch: Current epoch
            iteration: Current iteration
            critic_cond: Conditioning forwarded to the ``discriminator(pred)``
                call in the adversarial branch below (#1931). ``None``/``{}``
                reproduces the unconditioned call byte-for-byte.

                **Declared explicitly, not read out of ``**kwargs``**, and that
                is load-bearing: ``_call_safe_loss`` forwards this method's
                ``**kwargs`` to every reconstruction loss whose signature has a
                ``**kwargs`` of its own. A ``critic_cond`` riding in there would
                reach an arbitrary loss as a stray keyword. Naming it in the
                signature captures it here, so it can only ever reach the
                critic.
            diffusion_pair: Optional ``(prediction, target)`` for the ``diffusion``
                term when it differs from ``(pred, target)``. The epsilon-prediction
                arms pass ``(eps_hat, noise)`` here while ``pred`` is the x0 estimate
                that the image and data-consistency terms score.
            extra_components: Raw terms the strategy computes inline (the pre-DC pair),
                keyed by their weight-table name. They join the one stack below, so the
                table weighs each exactly once, under warm-up, schedule and NaN policy.
                Named here so they never reach a loss as a stray keyword.
            **kwargs: timesteps, context, etc.

        Returns:
            LossOutput with total loss and components
        """
        components: dict[str, torch.Tensor] = {}
        diff_pred, diff_target = diffusion_pair if diffusion_pair is not None else (pred, target)
        # Weight overrides for the stack: a term that arrives pre-weighted is
        # stacked at 1.0 so its lambda is applied once.
        preweighted: dict[str, float] = {}

        logger.debug(f"STDOUT: LossComputer Compute. Pred: {pred.shape}, Target: {target.shape}")

        # 1. DIFFUSION LOSS (main loss)
        lambda_diffusion = self._get_loss_weight("diffusion", epoch, iteration=iteration)
        if lambda_diffusion > 0:
            if self.diffusion_loss_fn:
                diffusion_loss = _call_safe_loss(
                    self.diffusion_loss_fn, diff_pred, diff_target, **kwargs
                )
            else:
                # Fallback: MSE loss
                diffusion_loss = _complex_safe_mse(diff_pred, diff_target, counter=self._nonfinite)
            components["diffusion"] = diffusion_loss

        # 2. RECONSTRUCTION LOSS (optional, at specific timesteps), keyed and weighted
        # under the term the slot computes so its CSV column and its lambda agree.
        recon_slot = self._recon_fallback_name or "reconstruction"
        lambda_recon = self._get_loss_weight(recon_slot, epoch, iteration=iteration)
        # The `reconstruction` slot is a FALLBACK (`_initialize_losses`
        # auto-wires complex_l1/l1 off their lambdas when nothing was
        # injected). When the SAME term arrives via losses_dict (the
        # LossBuilder path), computing the slot too double-counts it — on
        # exp_11 complex_l1 ran at an effective 2.0 (slot at 1.0 + dynamic
        # component at lambda_complex_l1). Skip the fallback in that case;
        # an externally-injected reconstruction_loss_fn is unaffected.
        _fallback_duplicated = (
            self._recon_fallback_name is not None
            and losses_dict is not None
            and self._recon_fallback_name in losses_dict
        )
        if lambda_recon > 0 and self.reconstruction_loss_fn and not _fallback_duplicated:
            # Only apply at final diffusion steps (low noise)
            timesteps = kwargs.get("timesteps")
            if timesteps is not None and torch.all(timesteps < 50):  # Final 50 steps
                recon_loss = _call_safe_loss(self.reconstruction_loss_fn, pred, target, **kwargs)
                components[recon_slot] = recon_loss

        # 3. ADVERSARIAL LOSS (optional, for adversarial diffusion)
        lambda_adv = self._get_loss_weight("adversarial", epoch, iteration=iteration)
        discriminator = kwargs.get("discriminator", self.discriminator)

        if lambda_adv > 0 and discriminator is not None:
            # This branch used to be a bare ``pass`` guarded by an
            # ``and self.adversarial_loss_fn`` that could never be true --
            # ``adversarial_loss_fn`` is set to ``None`` in ``__init__`` and
            # assigned nowhere. So an arm could declare a non-zero adversarial
            # weight AND attach a discriminator, satisfy every precondition, and
            # receive no adversarial gradient at all. The comment said "usually
            # handled in strategy"; ``DiffusionTrainingStrategy`` has no
            # adversarial term either, so nothing computed it (#1669).
            #
            # A silently-dropped loss term is the exact shape non-negotiable 3
            # forbids: the run trains, the logs look like an adversarial run,
            # and the number is wrong. Until the generator-side term is wired to
            # its one owner (``UnifiedGANLossComputer``, which already resolves
            # the adversarial library and its pre-weighting), refuse the
            # configuration instead of honouring half of it.
            if self.adversarial_loss_fn is None:
                # Weight declared, critic attached, and no loss object to score
                # with. Refuse rather than train on the reconstruction term
                # alone: a run that silently drops a declared loss is
                # indistinguishable in its logs from one that honours it, which
                # is exactly what non-negotiable 3 forbids.
                raise ValueError(
                    f"losses.adversarial is declared (~{lambda_adv}) and a "
                    "discriminator is attached, but no adversarial loss object "
                    "could be built from this config, so the generator would "
                    "receive no adversarial gradient (#1669). Check "
                    "`losses.gan.gan_loss_type`, or set the adversarial weight "
                    "to 0 for a non-adversarial diffusion arm."
                )
            # ``critic_cond`` conditions the G step's critic call exactly as the
            # D step conditions its own (#1931). Both steps must score under the
            # same conditioning: a critic trained with labels but queried
            # without them is a different function, and the generator would be
            # chasing a gradient from a critic it never faces.
            fake_pred = discriminator(pred, **(critic_cond or {}))
            if hasattr(self.adversarial_loss_fn, "compute_generator_loss"):
                g_adv = self.adversarial_loss_fn.compute_generator_loss(
                    fake_outputs_d=fake_pred,
                    real_images=target,
                    fake_images=pred,
                )
            else:
                g_adv = self.adversarial_loss_fn(fake_pred, True)
            # ``gan_loss_library.compute_generator_loss`` returns a dict whose
            # entries are ALREADY scaled by their lambdas; re-weighting them
            # would double-count. Take only the adversarial entry -- the
            # reconstruction/perceptual terms in that dict are the GAN
            # generator's, and this generator's reconstruction objective is the
            # diffusion one computed above.
            if isinstance(g_adv, dict):
                adv = g_adv.get("g_adv_loss")
                if adv is None:
                    raise ValueError(
                        "the adversarial loss library returned no `g_adv_loss` "
                        f"(keys: {sorted(g_adv)}); refusing to guess which entry "
                        "is the adversarial term (#1669)."
                    )
                components["adversarial"] = adv
            else:
                components["adversarial"] = g_adv * lambda_adv
            # Both branches already carry ``lambda_adv``; stacked at its own weight
            # the term would train at ``lambda_adv**2``.
            preweighted["adversarial"] = 1.0

        # 4. DYNAMIC COMPONENT LOSSES (from LossBuilder)
        if losses_dict:
            for loss_name, loss_fn in losses_dict.items():
                # Skip if already computed or special keys
                # gradient_penalty and r1 are adversarial regularization losses
                # that require discriminator context — handled by GAN strategy
                if loss_name in components or loss_name in [
                    "diffusion",
                    "reconstruction",
                    "adversarial",
                    "gradient_penalty",
                    "r1",
                    "r1_regularization",
                ]:
                    continue

                try:
                    # CRITICAL DEBUG: Log exact shapes before each loss
                    logger.debug(
                        f"[Loss {loss_name}] BEFORE: pred.shape={pred.shape} (complex={torch.is_complex(pred)}), "
                        f"target.shape={target.shape} (complex={torch.is_complex(target)})"
                    )

                    # TI-CCD High-Fidelity Loss Suite: Apply exclusively to Target channels
                    pred_for_loss = pred
                    target_for_loss = target

                    if loss_name in [
                        "sense_adjoint_phase",
                        "sobolev_frequency",
                        "log_spectral",
                    ]:
                        # Isolate the target channels (the second half, e.g., last 8 channels out of 16)
                        if pred.shape[1] > target.shape[1]:
                            # If pred has more channels (e.g., 16 vs 8), take the last target.shape[1] channels
                            pred_for_loss = pred[:, -target.shape[1] :]
                        elif pred.shape[1] >= 16 and target.shape[1] >= 16:
                            # If both have 16 channels, Target is the second half
                            half_c = pred.shape[1] // 2
                            pred_for_loss = pred[:, half_c:]
                            target_for_loss = target[:, half_c:]

                    elif loss_name == "lpips":
                        # LPIPS expects 3-channel input (RGB). Adapt channels if needed.
                        if pred_for_loss.shape[1] != 3:
                            if pred_for_loss.shape[1] > 3:
                                pred_for_loss = pred_for_loss[:, :3]
                            else:
                                pred_for_loss = pred_for_loss.repeat(1, 3, 1, 1)[:, :3]

                        if target_for_loss.shape[1] != 3:
                            if target_for_loss.shape[1] > 3:
                                target_for_loss = target_for_loss[:, :3]
                            else:
                                target_for_loss = target_for_loss.repeat(1, 3, 1, 1)[:, :3]

                    # Compute loss with filtered kwargs (e.g., passing 'smaps')
                    loss_val = _call_safe_loss(loss_fn, pred_for_loss, target_for_loss, **kwargs)

                    # Guarded, not lazy-formatted: the f-string evaluated
                    # ``.item()`` before handing the message to a logger that
                    # discards it, so every dynamic component paid a
                    # device->host sync on every step at any log level.
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[Loss %s] OK: loss_val=%s",
                            loss_name,
                            loss_val.item() if isinstance(loss_val, torch.Tensor) else loss_val,
                        )
                    if isinstance(loss_val, torch.Tensor):
                        # Store the RAW component. Weighting is applied exactly
                        # ONCE downstream in ``_stack_components`` (base.py:285-289)
                        # via ``_get_loss_weight``. The previous pre-multiply
                        # here caused a w^2 double-application — invisible only
                        # while every survivor resolved to 1.0. With the
                        # 2026-05-30 DC-blob L1 rebalance
                        # (lambda_log_spectral=0.1, lambda_sobolev_kspace=0.05)
                        # the squaring would re-suppress the very k-space
                        # fidelity terms we are restoring (0.1 -> 0.01). This
                        # edit MUST land with the losses.reconstruction/
                        # losses.physics YAML rebalance; a partial apply is
                        # worse than no change.
                        components[loss_name] = loss_val
                except Exception as _exc:
                    # CRITICAL: Log full traceback and shapes for debugging shape mismatches
                    import traceback

                    logger.error(
                        f"[Loss {loss_name}] FAILED with shape pred={pred.shape}, target={target.shape}. "
                        f"Error: {type(_exc).__name__}: {_exc}"
                    )
                    logger.error(f"Traceback:\n{traceback.format_exc()}")
                    # Re-raise to fail loudly
                    raise

        for name, value in (extra_components or {}).items():
            if name in components:
                raise ValueError(f"inline term {name!r} collides with a computed component.")
            components[name] = value

        # 5. COMPUTE TOTAL LOSS
        total = self._stack_components(
            components, weights=preweighted, epoch=epoch, iteration=iteration
        )
        self._nonfinite.report_into(components, like=total)

        return LossOutput(total=total, components=components, metrics={})

    def compute_forward_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        timesteps: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute loss for forward diffusion pass (most common).

        Args:
            pred: Model prediction (what noise/score to subtract)
            target: Ground truth (actual noise added)
            timesteps: Diffusion timesteps (B,) with values [0, T]
            epoch: Current epoch
            **kwargs: Additional context

        Returns:
            LossOutput
        """
        components: dict[str, torch.Tensor] = {}

        # Main diffusion loss - compute for all timesteps
        if self.diffusion_loss_fn:
            loss = self.diffusion_loss_fn(pred, target)
        else:
            loss = _complex_safe_mse(pred, target, counter=self._nonfinite)

        components["diffusion_forward"] = loss

        # Optional: weight by timestep (common in diffusion)
        if hasattr(self.config, "loss_schedule"):
            schedule = self.config.loss_schedule
            if schedule == "snr":
                # SNR weighting (from Imagen)
                weights = self._compute_snr_weights(timesteps)
                loss = (loss * weights).mean()
            elif schedule == "timestep":
                # Linear timestep weighting
                max_t = kwargs.get("max_timesteps", 1000)
                weights = (timesteps.float() + 1.0) / max_t
                loss = (loss.mean(dim=(1, 2, 3)) * weights).mean()

        total = loss * self._get_loss_weight("diffusion", epoch, iteration=iteration)
        self._nonfinite.report_into(components, like=total)

        return LossOutput(total=total, components=components, metrics={})

    def _compute_snr_weights(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Compute SNR weighting for diffusion loss.

        Higher SNR at early timesteps -> lower weight
        Lower SNR at later timesteps -> higher weight

        Args:
            timesteps: (B,) timestep tensor

        Returns:
            (B,) weight tensor
        """
        # This would use actual alphas/sigmas from schedule
        # Placeholder implementation
        max_t = 1000
        # Simple linear mapping
        weights = (timesteps.float() + 1.0) / max_t
        return weights

    def validate_config(self) -> None:
        """Validate diffusion config."""
        required = ["num_timesteps"]
        for attr in required:
            if not hasattr(self.config, attr):
                raise ValueError(f"Diffusion config missing: {attr}")


class UnifiedReconstructionLossComputer(BaseLossComputer):
    """Unified reconstruction loss computer (non-diffusion).

    Used for standard reconstruction models without diffusion.
    """

    stamped_component_keys: ClassVar[frozenset[str]] = frozenset({NONFINITE_SUBSTITUTIONS_KEY})

    def __init__(self, config: Any, device: torch.device = DEFAULT_LOSS_DEVICE):
        """Initialize reconstruction loss computer."""
        self.l1_loss_fn: torch.nn.Module | None = None
        self.l2_loss_fn: torch.nn.Module | None = None
        self.perceptual_loss_fn: torch.nn.Module | None = None
        super().__init__(config, device)
        self._logged_left_out: set[str] = set()

    def _initialize_losses(self) -> None:
        """Initialize loss functions."""
        pass

    def _left_out(self, name: str, loss_fn: Any, available: Mapping[str, bool] | None) -> bool:
        """Whether ``name`` needs an answer this batch is marked as lacking (a real scan has no
        lesion mask), so the step trains on the other terms alone."""
        absent = absent_answers(loss_fn, available)
        if absent and name not in self._logged_left_out:
            self._logged_left_out.add(name)
            logger.info("[Loss %s] left out of batches without %s", name, absent)
        return bool(absent)

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        """Compute reconstruction losses.

        Args:
            pred: Reconstructed image
            target: Ground truth image
            epoch: Current epoch
            iteration: Current iteration
            **kwargs: Additional context

        Returns:
            LossOutput with total loss and components
        """
        components: dict[str, torch.Tensor] = {}
        # A built module owns its term (it carries the domain bridge); the raw path is
        # only for a lambda-only declaration, which the builder does not build.
        built = _builder_recon_modules(losses_dict)
        available = kwargs.pop("available", None)
        left_out: list[str] = []

        # 1. L1 LOSS (only when declared: an undeclared l1 must not train at the schema default, #2280)
        lambda_l1 = resolve_loss_weight(
            self._weight_table,
            "l1",
            iteration=iteration,
            scheduled=getattr(self, "scheduled_weights", None),
            declared_only=True,
        )
        if lambda_l1 > 0:
            l1_fn = built.get("l1")
            components["l1"] = (
                _call_safe_loss(l1_fn, pred, target, **kwargs)
                if l1_fn is not None
                else _complex_safe_l1(pred, target, counter=self._nonfinite)
            )

        # 2. L2 LOSS
        lambda_l2 = self._get_loss_weight("l2", epoch, iteration=iteration)
        if lambda_l2 > 0:
            l2_fn = built.get("l2")
            components["l2"] = (
                _call_safe_loss(l2_fn, pred, target, **kwargs)
                if l2_fn is not None
                else _complex_safe_mse(pred, target, counter=self._nonfinite)
            )

        # 3. PERCEPTUAL LOSS
        lambda_percep = self._get_loss_weight("perceptual", epoch, iteration=iteration)
        if lambda_percep > 0 and self.perceptual_loss_fn:
            percep_loss = _call_safe_loss(self.perceptual_loss_fn, pred, target, **kwargs)
            components["perceptual"] = percep_loss

        # 4. PINN LOSS
        # Check if PINN loss was computed externally (passed via kwargs or components)
        pinn_loss = kwargs.get("pinn_loss")
        if pinn_loss is not None:
            if isinstance(pinn_loss, torch.Tensor):
                components["pinn"] = pinn_loss
            else:
                # If it's a module, we can't run it here without inputs, assume handled externally
                pass

        # 5. DYNAMIC COMPONENT LOSSES (from LossBuilder)
        if losses_dict:
            for loss_name, loss_fn in losses_dict.items():
                # Skip if already computed
                if loss_name in components:
                    continue

                # Adversarial regularization losses (gradient_penalty, r1*)
                # need discriminator context and are owned by the GAN
                # strategy — they would error if invoked here.  Unconditional
                # skip is correct.
                if loss_name in ADVERSARIAL_REGULARIZATION_LOSSES:
                    continue

                # Skip l1/l2 only when the explicit block ran: during the l1 warm-up the
                # same module runs here at weight 0, so the components are never empty.
                canonical = canonical_loss_name(loss_name)
                if canonical in ("l1", "l2") and canonical in components:
                    continue
                if self._left_out(loss_name, loss_fn, available):
                    left_out.append(loss_name)
                    continue

                try:
                    # Most losses take (pred, target)
                    # Use _call_safe_loss to pass compatible kwargs like smaps
                    loss_val = _call_safe_loss(loss_fn, pred, target, **kwargs)
                    if isinstance(loss_val, torch.Tensor):
                        components[loss_name] = loss_val
                except ValueError as e:
                    # F-LOSSFAIL / 2026-05-20 — CLAUDE.md pitfall #9 (no
                    # silent fallbacks). A ValueError from a loss is
                    # almost always a shape/channel mismatch, i.e., a
                    # configuration bug that MUST be fixed before
                    # training is meaningful. Previously this branch
                    # only logged a warning, so the smoke run would
                    # complete 10 iters with ``loss=0.0000`` and look
                    # green. Re-raise so the failure is loud.
                    raise ValueError(
                        f"Loss '{loss_name}' raised ValueError during "
                        f"_compute_declarative_losses_with_warmup: "
                        f"{e}. This is a shape / channel / dtype "
                        f"configuration mismatch that must be fixed "
                        f"(CLAUDE.md pitfall #9 forbids silent loss "
                        f"failure)."
                    ) from e
                except Exception as e:
                    # Any other failure drops the term from the gradient while the run
                    # stays green (a coil-map barrier that errors trains the arm as its
                    # control), so it raises too.
                    raise RuntimeError(
                        f"Loss '{loss_name}' failed during "
                        f"_compute_declarative_losses_with_warmup: {type(e).__name__}: {e}. "
                        "A declared loss that cannot be computed would otherwise be dropped "
                        "from the objective in silence (CLAUDE.md pitfall #9)."
                    ) from e

        # F-LOSSFAIL / 2026-05-20 — if NO loss component succeeded, the
        # total is a disconnected zero with no upstream graph; training
        # silently runs with ``loss=0`` and gradients are noise. Surface
        # this as a hard error.
        if not components:
            scheduled = getattr(self, "scheduled_weights", None) or {}
            zeroed = sorted(k for k, v in scheduled.items() if float(v) == 0.0)
            hint = (
                f" A loss_schedule rule has set weight 0.0 for {zeroed}, so every "
                f"declared loss is currently gated off (schedule + warmup); disable a "
                f"term only while another stays active."
                if zeroed
                else " Check the loss-block configuration and the model's output "
                "shape against each declared loss."
            )
            raise RuntimeError(
                "All declared losses failed to compute (components is empty). "
                "Training would proceed with a disconnected zero total, which is a "
                "silent failure (CLAUDE.md pitfall #9)." + hint
            )

        # Compute total
        total = self._stack_components(components, epoch=epoch, iteration=iteration)
        self._nonfinite.report_into(components, like=total)
        # Logged as "no value", which a 0 in the loss table would not say.
        components.update(dict.fromkeys(left_out, total.new_full((), float("nan"))))

        return LossOutput(total=total, components=components, metrics={})


__all__ = [
    "NONFINITE_SUBSTITUTIONS_KEY",
    "NonFiniteSubstitutionCounter",
    "UnifiedDiffusionLossComputer",
    "UnifiedReconstructionLossComputer",
]

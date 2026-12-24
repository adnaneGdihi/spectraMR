"""Critic domain alignment helpers of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.models.losses.critic_domain import (
    DomainAdaptedCritic,
    resolve_conversion,
    to_critic_input,
)
from spectramr.models.losses.critic_domain_config import (
    critic_accepts_complex,
    critic_component_name,
    critic_input_domain,
    loss_output_domain,
)


def _align_for_critic(
    fake: torch.Tensor,
    real: torch.Tensor,
    critic_takes_complex: bool = False,
    *,
    generator_domain: str | None = None,
    critic_domain: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put both critic inputs on one device, in the critic's declared domain.

    The GAN strategy's D step carries the device and realification guards;
    the diffusion copy was written without them. Both matter more here, not
    less: a diffusion arm may well predict in k-space, and a real-valued
    conv critic fed a complex tensor either raises or silently drops the
    imaginary half.

    **This method used to refuse the domain half of that job**, on the
    grounds that inserting an ``ifft2c`` would be an invisible substitution.
    That reasoning held only while the critic's domain was unknown -- a
    transform chosen from a *suspicion* is exactly the silent substitution
    non-negotiable 3 forbids. It no longer applies: the generator declares
    ``losses.policy.output_domain`` and the critic declares ``input_domain``
    on its own registration, so when the two differ the transform is
    *stated by the configuration*, not guessed from tensor shape. That is
    the same declared conversion ``mixins/kspace.py:45-105`` already
    performs for model inputs. Undeclared on either side still converts
    nothing -- 18 of 19 registered critics declare no domain, and their
    behaviour is byte-identical.

    Domain first, representation second: complex tensors are stacked as
    (real, imag) on the channel axis -- the representation
    ``GANTrainingStrategy._train_discriminator_step`` uses -- and doing that
    before an FFT would transform a tensor whose channels no longer mean
    real and imaginary parts.

    ``critic_takes_complex`` is read off the critic's own registration
    (``accepts_complex``) rather than guessed. It matters because
    realification is applied to each side INDEPENDENTLY, and on this path
    the two sides do not arrive alike: ``fake`` comes from the generator
    already real and INTERLEAVED (``[R1,I1,R2,I2,...]``), while ``real`` is
    ``target_batch``, which may still be complex and would be stacked as a
    BLOCK (``[R1,R2,...,I1,I2,...]``). A critic fed that pair separates real
    from fake on channel order alone. Rather than change the block
    convention -- ``GANTrainingStrategy`` shares it, and 25 live GAN arms
    depend on it -- a critic that declares it consumes complex is handed
    both sides untouched and owns the conversion itself. Note the CONVERTED
    path escapes that asymmetry for free: both sides pass through complex
    and come out block.

    The conversion itself lives in ``critic_domain.to_critic_input``, which
    the G step calls through ``DomainAdaptedCritic`` -- one owner, because a
    critic converted on the D step and not the G step would score images
    while training and k-space while scoring the generator, which is worse
    than converting on neither (non-negotiable 17).

    **One ``generator_domain`` governs BOTH sides, and that is not an
    oversight to be "fixed" by giving ``real`` a domain of its own.** The
    reading that invites it -- ``real`` is data, so its domain is a *data*
    fact and belongs to ``data.domain.output`` -- was true of the tensor
    this parameter used to receive and is false of the one it receives now.
    Since the caller was corrected to pass ``prepared_target``, ``real`` is
    the tensor the reconstruction losses are computed against, and that
    tensor is in ``losses.policy.output_domain`` **by construction**:
    ``DifferentiableFourierBridge.forward`` (``physics_losses.py``) projects
    ``k_pred`` AND ``k_target`` through the same ``_kspace_to_image``, so the
    whole loss pipeline already requires prediction and target to share one
    domain. Resolving ``real`` from a second field would be a second
    resolver for a quantity that already has an owner -- both would compute
    a plausible answer, both would have passing tests, and the divergence
    would surface as a wrongly-transformed critic input rather than an error
    (non-negotiable 17). ``test_align_for_critic_uses_one_domain_for_both``
    pins this; it goes red if a second resolver is introduced here.

    Args:
        fake: the generator's output for this step.
        real: the target the ``fake`` was prepared against -- the *prepared*
            target, not the raw batch, and so in ``generator_domain`` by the
            construction described above. Not an independently-resolved
            domain: see the paragraph above before adding one.
        critic_takes_complex: the critic's ``accepts_complex`` capability.
        generator_domain: ``losses.policy.output_domain`` -- the domain of
            BOTH ``fake`` and ``real``, for the reason stated above.
        critic_domain: the critic's declared ``input_domain``, or None.

    Returns:
        ``(fake, real)`` on one device, in the critic's declared domain.
    """
    if fake.device != real.device:
        fake = fake.to(real.device)
    return (
        to_critic_input(
            fake,
            from_domain=generator_domain,
            to_domain=critic_domain,
            takes_complex=critic_takes_complex,
        ),
        to_critic_input(
            real,
            from_domain=generator_domain,
            to_domain=critic_domain,
            takes_complex=critic_takes_complex,
        ),
    )


def _critic_component_name(config: Any) -> str | None:
    """The registered name of this arm's critic, or ``None`` (#1931).

    Thin delegate. The one owner moved to
    ``models.losses.critic_domain_config.critic_component_name`` in #1921, because
    ``models/losses/computers/unified_gan.py`` needs the same fact and may
    not import ``infrastructure/`` (non-negotiable 5). This staticmethod
    stays as the strategy-side spelling; it holds no logic of its own.

    **The one owner of this resolution** (non-negotiable 17). Two callers
    need the same fact -- ``_critic_accepts_complex`` (does it take complex
    input) and ``_critic_conditioning`` (may it be sent t/contrast) -- and
    they had drifted into two spellings: guarded direct access in one,
    ``getattr(getattr(config, "model", None), "discriminator_component",
    None)`` in the other.

    The getattr spelling is not merely untidy. It answers ``None`` for a
    field that was RENAMED exactly as for one legitimately absent, so a
    schema drift silently reports "this arm has no critic" and the caller
    degrades instead of raising -- non-negotiable 3's silent fallback, and
    the defect ``2e765cc4b`` fixed on the other reader while this one kept
    it. It is also the shape #368 banned and
    ``test_diffusion_reads_config_directly_not_via_getattr_fallback`` pins.

    ``model`` and ``discriminator_component`` are declared schema fields and
    are read directly, so a rename raises ``AttributeError``. Only the two
    states the schema really allows are absorbed: an arm with no model block
    (``model is None``) and one with no critic configured
    (``discriminator_component is None``, or a blank name).
    """
    return critic_component_name(config)


def _critic_accepts_complex(config: Any) -> bool:
    """Whether the configured critic declares ``accepts_complex``.

    Reads the ``ModelCapabilities`` dataclass -- the single owner of every
    capability flag since #1916 -- so either spelling is correct now. This
    one is kept because it reads the owner directly rather than through a
    helper.

    This docstring used to FORBID ``model_supports``, and the ban was
    right at the time: that helper looked the flag up with
    ``entry.get(capability)`` at the *top level* of the registry entry,
    where the nested flags were simply absent. The two readers shared no
    models at all. Measured over 588 entries at the fix, nested vs
    top-level: ``accepts_complex`` 20 vs 0, ``requires_paired_data``
    71 vs 0, ``expects_real_imag_interleaved`` 11 vs 0,
    ``supports_contrast_conditioning`` 0 vs 28 -- 130 disagreements, now
    0. The top-level surface is deleted and
    ``test_no_entry_carries_a_top_level_capability_key`` keeps it deleted.
    """
    return critic_accepts_complex(config)


def _critic_for_domain(self, critic: Any) -> Any:
    """The critic, wrapped only if the G step must convert its input (#1920).

    Returns the critic ITSELF whenever no conversion is required, which is
    every arm that leaves either side undeclared and every arm whose two
    declarations agree. That path is byte-identical to the behaviour before
    this seam existed -- it matters, because it is the path all 58
    kspace_filling arms take.

    When the declarations differ, the wrapper applies exactly the transform
    ``_align_for_critic`` applies on the D step, from the same owner. The
    two must not diverge: a critic converted on one step and not the other
    sees images while training and k-space while scoring the generator.

    Args:
        critic: ``discriminator_model``, possibly None.

    Returns:
        The critic, or a :class:`DomainAdaptedCritic` wrapping it.
    """
    if critic is None:
        return None
    config = self.env.config if self.env else self.config
    generator_domain = loss_output_domain(config)
    critic_domain = critic_input_domain(config)
    if resolve_conversion(generator_domain, critic_domain) is None:
        return critic
    return DomainAdaptedCritic(
        critic,
        from_domain=generator_domain,
        to_domain=critic_domain,
        takes_complex=self._critic_accepts_complex(config),
    )

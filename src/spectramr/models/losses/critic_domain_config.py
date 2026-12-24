"""Where a config names the critic, and the domains its loss and critic declare."""

from __future__ import annotations

from typing import Any

from spectramr.models.registry import get_model_capabilities


def critic_component_name(config: Any) -> str | None:
    """The registered name of this arm's critic, or ``None``.

    **The one owner of this resolution** (non-negotiable 17). Four callers need
    the same fact -- ``critic_input_domain`` (what space does it score in),
    ``critic_accepts_complex`` (does it take complex input),
    ``UnifiedGANLossComputer._resolve_critic_seam`` (is a conversion owed) and
    ``DiffusionTrainingStrategy._critic_conditioning`` (may it be sent
    t/contrast) -- and they had drifted into two spellings.

    **The direct attribute reads are the contract, not untidiness.** A
    ``getattr(model, "discriminator_component", None)`` answers ``None`` for a
    field that was RENAMED exactly as for one legitimately absent: the arm would
    report "no critic", every caller would silently degrade -- no conversion, no
    complex input, no conditioning -- and the run would train to completion with
    a critic scored in the wrong space. That is non-negotiable 3's silent
    fallback and the shape #368 bans. ``2e765cc4b`` removed the getattr chain
    from the capability reader for this reason, and
    ``test_a_renamed_discriminator_component_raises_rather_than_reporting_false``
    plus ``test_the_conditioning_reader_is_as_loud_as_the_capability_reader``
    (both in ``tests/unit/infrastructure/training/strategies/``) pin it. Electing
    this function as the one owner (non-negotiable 17) inherits that bar rather
    than lowering it (non-negotiable 20).

    **So an object without the field is a defective test double, not a config.**
    ``discriminator_component`` is a declared field on ``ModelConfigSchema``
    (``config/schemas/model.py``), and Pydantic materializes every declared field
    on every instance -- it is present, defaulted to ``None``, on every real
    config that has ever existed. Nothing reaching this function from production
    can lack it. A double that does is asserting a schema shape the schema does
    not have, and the ``AttributeError`` naming the field is the correct report.

    Only the states the schema really allows are absorbed: no model block, no
    critic configured, or a blank name.
    """
    model = config.model
    component = model.discriminator_component if model is not None else None
    if component is None or not component.name:
        return None
    return str(component.name)


def critic_accepts_complex(config: Any) -> bool:
    """Whether the configured critic declares ``accepts_complex``.

    Read through ``get_model_capabilities``, NOT ``model_supports``: the latter
    looks the flag up with ``entry.get(capability)`` at the TOP level of the
    registry entry, while the real capability flags live nested in
    ``entry["capabilities"]``. It therefore answers False for every model that
    declares ``accepts_complex``. Do not "simplify" this call back to it.
    Tracked as #1916.
    """
    name = critic_component_name(config)
    if name is None:
        return False
    caps = get_model_capabilities(name)
    return bool(caps is not None and caps.accepts_complex)


def critic_input_domain(config: Any) -> Any:
    """The configured critic's declared ``input_domain``, or None.

    Read through ``get_model_capabilities`` rather than ``model_supports`` for
    the reason ``critic_accepts_complex`` documents: the capability flags live
    nested under ``entry["capabilities"]``, and the top-level lookup answers
    None for every model that declares one (#1916).
    """
    name = critic_component_name(config)
    if name is None:
        return None
    caps = get_model_capabilities(name)
    return None if caps is None else caps.input_domain


def loss_output_domain(config: Any) -> str | None:
    """The domain the loss reads the output in (``losses.policy.output_domain``), or None.

    ``losses.policy.output_domain`` is the SSOT rather than
    ``model.model_domain`` or the generator's registered ``output_domain``:
    across all 60 kspace_filling arms the three agree, and this is the one the
    loss bridge already keys on, so electing it keeps the critic seam and the
    loss bridge from ever disagreeing (non-negotiable 17).
    """
    policy = getattr(config.losses, "policy", None)
    domain = getattr(policy, "output_domain", None)
    return str(domain) if domain is not None else None

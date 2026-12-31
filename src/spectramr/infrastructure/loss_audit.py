"""Startup loss check: every configured loss name resolves to a registered loss.

Registry-only, so it constructs no loss module; the training director builds the run's
losses once, later (non-negotiable 26).
"""

from spectramr.config.schemas.loss import LossConfigSchema


def verify_startup_losses(
    config: LossConfigSchema, inline: frozenset[str] = frozenset()
) -> bool:
    """Verify loss configuration on startup (fail-fast, registry-only).

    This is a *cheap* pre-flight check: it confirms every loss name in
    the declarative v6.0 ``kspace_losses`` / ``image_losses`` /
    ``complex_losses`` lists resolves to a registered loss, **without
    constructing any loss module**.

    Previously this ran the full ``LossBuilder(...).build()`` chain on
    CPU — instantiating e.g. ``perceptual`` → a VGG19 backbone — only to
    discard the result (the training director builds the real losses
    again later; see ``bootstrap.py`` PHASE 5.5). That made every
    ``train`` / ``audit`` cold start pay a redundant VGG load. The
    list-based names are exactly the ones the builder routes through
    :func:`create_loss`, so a registry-membership check is authoritative
    for them (a missing name would raise ``Unknown loss`` at build time).

    Loss names handled by the builder's composite / strategy paths (GAN
    ``adversarial``, ``r1``, VQ ``commitment``, ...) and the legacy
    flag-based path are validated authoritatively when the director
    constructs them — that build is still fail-loud, so a bad name there
    aborts before training, just slightly later than this pre-check.

    Args:
        config: LossConfigSchema instance.
        inline: Canonical names the arm's strategy computes itself, which it alone may list.

    Returns:
        True if validation passed.

    Raises:
        RuntimeError: If a configured list-based loss name is not
            registered.
    """
    from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
    from spectramr.models.losses.registry import LossRegistry
    from spectramr.models.losses.weights import canonical_loss_name

    list_loss_names: list[str] = []
    for attr in LOSS_LIST_DOMAINS:
        for component in getattr(config, attr, None) or []:
            name = getattr(component, "name", None)
            if name:
                list_loss_names.append(name)

    refused = [
        n
        for n in list_loss_names
        if not LossRegistry.is_selectable(n) and canonical_loss_name(n) not in inline
    ]
    if refused:
        available = ", ".join(LossRegistry.list_selectable())
        error_details = "\n".join(f"  - {n}: {LossRegistry.refusal_reason(n)}" for n in refused)
        raise RuntimeError(
            f"Loss configuration validation failed:\n{error_details}\n\n"
            f"Registered losses: {available}\n"
            f"Please fix the configured loss name(s) and try again."
        )

    return True

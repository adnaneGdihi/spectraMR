"""Errors raised by the EMA shadow update and the validation-time EMA swap."""


class EMAKeyMismatchError(RuntimeError):
    """The shadow and the live model share no state-dict keys.

    Raised rather than skipped because the blend loop is key-matched: a shadow
    whose keys are all absent from the live model blends **nothing**, every
    step, without raising. Every observable stays healthy — ``num_updates``
    increments, the decay ramp advances, the checkpoint writes an
    ``ema_state`` — and the only symptom is that EMA and non-EMA numbers
    coincide, which reads as "EMA did not help on this arm" (#2172).

    The cause is always a wrapper asymmetry: the shadow is deep-copied from the
    bare module at build time, while the live model handed to :meth:`update`
    has since been wrapped by ``DistributedDataParallel`` / ``FSDP`` /
    ``DeepSpeedEngine`` / ``torch.compile``, each of which prefixes every key.
    Unwrap with ``spectramr.core.module_utils.unwrap_model`` before calling.
    """


class EMAWeightRestoreError(RuntimeError):
    """Validation's EMA swap could not put the training weights back.

    The swap overwrites the live generator in place and restores it afterwards
    from a clone. A tensor whose *shape* changed during the validation forward
    (a rebuilt ``channel_adapter``) can no longer accept its saved value, so
    that entry is dropped from the restore and the generator keeps the EMA
    value for it — permanently, and silently under ``strict=False``.

    Training would then continue from a blend of trained and shadow weights.
    That is unrecoverable rather than merely wrong, so it is raised rather than
    logged.
    """

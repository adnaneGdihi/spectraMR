"""Mask-accelerator kwargs built from the process arguments and from a config."""

from __future__ import annotations

from typing import Any

from spectramr.models.diffusion.kspace_process.undersampling_resolution import (
    resolve_undersampling_kwargs,
)


def build_accelerator_kwargs(
    *,
    max_acceleration: float,
    base_acceleration: float,
    center_fraction: float,
    min_center_fraction: float | None = None,
    seed: int | None = 42,
    schedule_type: str = "linear",
    schedule_kwargs: dict[str, Any] | None = None,
    enforce_nested: bool = False,
    nested_tolerance: float = 0.5,
    mask_direction: str | None = None,
    phase_encode_axis: int | None = None,
) -> dict[str, Any]:
    """Map resolved undersampling settings onto ``create_kspace_accelerator`` kwargs.

    SSOT for the *second* half of the translation. ``resolve_undersampling_kwargs``
    answers "what undersampling settings does this config declare?"; this answers
    "what does an accelerator constructor call them?". The two vocabularies are
    genuinely different — ``mask_seed``/``seed``, ``schedule_type``/
    ``acceleration_schedule``, ``mask_type`` naming the accelerator rather than
    being a kwarg of it, ``schedule_kwargs`` flattened rather than nested — and
    every call site that re-derived the mapping by hand got some of it wrong.

    An **allowlist**, deliberately, not a filter over ``model_dump()``. A dump
    emits every schema field including unset defaults, so a denylist silently
    grows a new junk kwarg each time the schema gains a field; that is how
    ``mixins/kspace.py`` came to forward seventeen names the accelerator does not
    read, and why it never translated ``mask_seed`` (issue #1059: ``seed=None``
    → global RNG → a cascade that is no longer nested, which cold diffusion's
    forward process assumes). Filtering against
    ``sampling._accelerator_kwarg_vocabulary()`` would not fix that — it drops
    ``mask_seed`` too, silently, which is pitfall #9 rather than a repair.

    Args:
        max_acceleration: Acceleration at ``t=T-1``, the last timestep.
        base_acceleration: Acceleration at ``t=0``.
        center_fraction: ACS fraction at low acceleration.
        min_center_fraction: ACS fraction at max acceleration, forwarded as
            declared (issue #534: an unforwarded value made every rung above
            R≈12 realise the same mask). ``None`` stays ``None``: every family
            already reads it as "the core is ``center_fraction``", and
            substituting that value here made the accelerators' build-time
            floor check treat an undeclared floor as a declared one (#2516).
        seed: Accelerator seed. Already the accelerator spelling — callers
            holding YAML's ``mask_seed`` must translate first, which
            ``resolve_undersampling_kwargs`` does.
        schedule_type: Acceleration schedule; forwarded as
            ``acceleration_schedule``.
        schedule_kwargs: Schedule parameters, flattened into the result.
        enforce_nested: Coerce ``M_{t+1} ⊆ M_t``.
        nested_tolerance: Minimum share of the family's own raw draw that the
            enforced mask must retain. NOT a share of ``1 / declared_R`` --
            see ``ColdDiffusionAccelerator`` for why that denominator was
            wrong.
        mask_direction: ``phase``/``readout``; omitted entirely when ``None``
            because the compat mapping rejects a non-axis.
        phase_encode_axis: ``data.acquisition.phase_encode_axis``, which
            ``phase``/``readout`` resolve through; omitted when ``None``.

    Returns:
        Keyword arguments accepted by ``create_kspace_accelerator``.
    """
    return {
        "max_acceleration": max_acceleration,
        "base_acceleration": base_acceleration,
        "center_fraction": center_fraction,
        "min_center_fraction": min_center_fraction,
        "seed": seed,
        "enforce_nested": enforce_nested,
        "nested_tolerance": nested_tolerance,
        **({} if mask_direction is None else {"mask_direction": mask_direction}),
        **({} if phase_encode_axis is None else {"phase_encode_axis": phase_encode_axis}),
        "acceleration_schedule": schedule_type,
        **(schedule_kwargs or {}),
    }


def accelerator_kwargs_from_config(
    acceleration_config: Any = None,
    overrides: dict[str, Any] | None = None,
    *,
    phase_encode_axis: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve an acceleration config straight to ``(pattern, accelerator_kwargs)``.

    Convenience composition of ``resolve_undersampling_kwargs`` and
    ``build_accelerator_kwargs`` for the call sites that construct a
    ``KSpaceMaskGenerator`` directly instead of going through
    ``KSpaceUndersamplingProcess``.

    ``mask_type`` becomes the generator's ``default_pattern`` (it names *which*
    accelerator, so it is not one of its kwargs), and ``enable_dynamic_mask`` /
    ``train_identity_rung`` are consumed here rather than forwarded: per-sample
    seed jitter is implemented by ``KSpaceUndersamplingProcess.q_sample`` and is
    training-only by design, and the timestep floor is a property of the
    diffusion process, not of a mask pattern — an accelerator has nothing to do
    with either. Dropping them is a translation, not a silent discard: the
    forwarded set below is enumerated explicitly, so the accelerator gate would
    reject an unknown kwarg rather than absorb it.

    Args:
        acceleration_config: ``AccelerationConfigSchema``, its ``model_dump()``,
            or a raw mapping.
        overrides: Secondary source, as in ``resolve_undersampling_kwargs``.
        phase_encode_axis: ``data.acquisition.phase_encode_axis``.

    Returns:
        ``(default_pattern, accelerator_kwargs)``.
    """
    resolved = resolve_undersampling_kwargs(
        acceleration_config, overrides, phase_encode_axis=phase_encode_axis
    )
    pattern = resolved["mask_type"]
    return pattern, build_accelerator_kwargs(
        max_acceleration=resolved["max_acceleration"],
        base_acceleration=resolved["base_acceleration"],
        center_fraction=resolved["center_fraction"],
        min_center_fraction=resolved["min_center_fraction"],
        seed=resolved["seed"],
        schedule_type=resolved["schedule_type"],
        schedule_kwargs=resolved["schedule_kwargs"],
        enforce_nested=resolved["enforce_nested"],
        nested_tolerance=resolved["nested_tolerance"],
        mask_direction=resolved.get("mask_direction"),
        phase_encode_axis=resolved.get("phase_encode_axis"),
    )

"""Physics options of the bounded reverse loops, and their validation.

Five ``model.model_kwargs`` keys select the physics-grounded pieces of the
reverse process (``docs/explanation/kspace_reverse_processes.md``, Algorithms
D-H). Each is validated here, once, and the generator, the sampler and the
``ConfigHealthChecker`` all call :func:`resolve_reverse_physics`, so the build
and the audit cannot disagree about a value.

``reverse_decay_envelope`` (F)
    ``off`` | ``per_sample`` | ``batch_pooled`` | ``per_sample_directional`` | ``per_sample_radial`` |
    ``batch_pooled_radial``. Fits the power-law decay of the measured bins and
    bounds every unmeasured bin by it (``reverse_decay``). A bin is one of the
    mask's lines (a row or a column, whichever axis the mask removes lines
    along), or with ``_radial`` a shell of radial ``|k|``, which a 2-D
    point mask (gaussian, variable density, radial, spiral) samples evenly where
    it samples no row whole (``reverse_decay_axis``). ``batch_pooled`` fits one
    slope across the batch with a per-sample amplitude, for rungs whose few
    measured bins leave a per-sample slope outside its valid range.
``reverse_projection`` (E, H)
    ``none`` | ``spirit`` | ``joint_tv``. A projection applied to each estimate
    after data consistency and before the energy bound: coil self-consistency
    (``reverse_spirit``) or joint total variation along the phase-encode
    direction (``reverse_joint_tv``).
``reverse_dc_trust`` (G)
    ``measured`` | ``fitted_decay``. With ``dc_method: noise_adaptive``,
    ``fitted_decay`` takes the Wiener signal power from the decay envelope
    instead of ``|y|^2`` and bounds each measured bin's departure from the
    measurement to ``3 sigma`` (``reverse_trust``).
``reverse_support_radius`` (D)
    Required by ``reverse_sampling_mode: support_ordered_dc`` and rejected by
    every other mode: the reach, in phase-encode lines, within which an
    unmeasured line counts as supported by a measured one.
``reverse_dc``
    ``per_step`` | ``unconstrained``. Under ``replace_freeze_dc`` (and ``_t0``)
    the measured lines are rewritten every step by ``dc_method`` applied to the
    x0 estimate; ``unconstrained`` writes the raw estimate there instead, so the
    measurement enters only as the initial state and the model's next input
    drifts from it: the control for a claim that per-step data consistency
    helps. Every other loop refuses it: ``additive`` discards the measured-line
    update until its last step, and the remaining loops pin or blend by
    construction.
``reverse_noise_order``
    ``before_bound`` | ``after_bound``. Where ``sampler_sigma`` noise enters an
    estimate: before the clamp (the default), which then bounds mean plus noise,
    or after it, so the clamp bounds only the mean and the noise keeps its spread.
    Declaring it at ``sampler_sigma: 0`` raises, since it then changes nothing.

No key changes the energy bound of the loop it runs in; each removes energy or
moves an estimate before the bound is applied, except ``reverse_noise_order:
after_bound``, which adds the noise after it. Plain
``additive`` and hard-freeze ``replace_freeze`` do not call the hooks, so a key
set under them would be unread and raises. ``additive`` also bounds nothing, so
``reverse_clip_ratio`` raises there too unless ``reverse_integrity_check`` reads it
as the ceiling it reports against (#2428).
"""

from __future__ import annotations

from dataclasses import dataclass

from spectramr.infrastructure.physics.data_consistency import DISABLED_DC_METHOD
from spectramr.models.diffusion.reverse_physics_constants import (
    DECAY_ENVELOPE_SHAPES,
    HARD_PINNED_REVERSE_MODE,
    HOOKED_REVERSE_MODES,
    LINE_ENVELOPE_AXIS,
    REVERSE_PHYSICS_KEYS,
    SUPPORT_ORDERED_REVERSE_MODE,
    UNBOUNDED_REVERSE_MODE,
    UNCONSTRAINABLE_REVERSE_MODES,
    VALID_DC_TRUST,
    VALID_DECAY_ENVELOPES,
    VALID_NOISE_ORDERS,
    VALID_OBSERVED_INPUT,
    VALID_PROJECTIONS,
    VALID_REVERSE_DC,
)


class ReversePhysicsError(ValueError):
    """A refused reverse-physics combination; ``code`` names which check fired."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ReversePhysics:
    """Resolved physics options of one sampler."""

    decay_envelope: str = "off"
    projection: str = "none"
    dc_trust: str = "measured"
    support_radius: int | None = None
    reverse_dc: str = "per_step"
    observed_input: str = "state"
    noise_order: str = "before_bound"


def _choice(key: str, value: object, valid: frozenset[str], default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str) or value not in valid:
        raise ReversePhysicsError("bad_value", f"{key}={value!r} is not one of {sorted(valid)}.")
    return value


def _support_radius(reverse_mode: str, value: object) -> int | None:
    key = REVERSE_PHYSICS_KEYS["support_radius"]
    if reverse_mode != SUPPORT_ORDERED_REVERSE_MODE:
        if value is not None:
            raise ReversePhysicsError(
                "radius_unread",
                f"{key} is read only by reverse_sampling_mode="
                f"{SUPPORT_ORDERED_REVERSE_MODE!r}; it was set under {reverse_mode!r}."
            )
        return None
    if value is None:
        raise ReversePhysicsError(
            "radius_missing",
            f"reverse_sampling_mode={SUPPORT_ORDERED_REVERSE_MODE!r} requires {key}, "
            "the reach in phase-encode lines within which a line counts as supported."
        )
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ReversePhysicsError("radius_bad", f"{key} must be an integer >= 1, got {value!r}.")
    return value


def resolve_reverse_physics(
    reverse_mode: str,
    dc_method: str,
    *,
    decay_envelope: object = None,
    projection: object = None,
    dc_trust: object = None,
    support_radius: object = None,
    reverse_dc: object = None,
    observed_input: object = None,
    noise_order: object = None,
) -> ReversePhysics:
    """Validate the physics keys against the mode and ``dc_method``; raise on any mismatch."""
    resolved = ReversePhysics(
        decay_envelope=_choice(
            REVERSE_PHYSICS_KEYS["decay_envelope"], decay_envelope, VALID_DECAY_ENVELOPES, "off"
        ),
        projection=_choice(
            REVERSE_PHYSICS_KEYS["projection"], projection, VALID_PROJECTIONS, "none"
        ),
        dc_trust=_choice(REVERSE_PHYSICS_KEYS["dc_trust"], dc_trust, VALID_DC_TRUST, "measured"),
        support_radius=_support_radius(reverse_mode, support_radius),
        reverse_dc=_choice(
            REVERSE_PHYSICS_KEYS["reverse_dc"], reverse_dc, VALID_REVERSE_DC, "per_step"
        ),
        observed_input=_choice(
            REVERSE_PHYSICS_KEYS["observed_input"], observed_input, VALID_OBSERVED_INPUT, "state"
        ),
        noise_order=_choice(
            REVERSE_PHYSICS_KEYS["noise_order"], noise_order, VALID_NOISE_ORDERS, "before_bound"
        ),
    )
    if resolved.observed_input != "state" and reverse_mode not in UNCONSTRAINABLE_REVERSE_MODES:
        raise ReversePhysicsError(
            "observed_unread",
            f"{REVERSE_PHYSICS_KEYS['observed_input']}={resolved.observed_input!r} is read only by "
            f"reverse_sampling_mode in {sorted(UNCONSTRAINABLE_REVERSE_MODES)}; under "
            f"{reverse_mode!r} the observed bins are not rewritten between calls."
        )
    if (
        resolved.observed_input != "state"
        and dc_method == "hard"
        and resolved.reverse_dc == "per_step"
    ):
        raise ReversePhysicsError(
            "observed_inert",
            f"{REVERSE_PHYSICS_KEYS['observed_input']}={resolved.observed_input!r} changes nothing "
            "under dc_method='hard': hard DC already pins the observed bins to the measurement."
        )
    if dc_method == DISABLED_DC_METHOD and resolved.reverse_dc != "unconstrained":
        raise ReversePhysicsError(
            "dc_none_constrained",
            f"dc_method={DISABLED_DC_METHOD!r} writes no data consistency, which only "
            "reverse_dc='unconstrained' runs; under reverse_dc="
            f"{resolved.reverse_dc!r} the reverse loop would need a DC operator."
        )
    if resolved.reverse_dc == "unconstrained":
        if reverse_mode not in UNCONSTRAINABLE_REVERSE_MODES:
            raise ReversePhysicsError(
                "unconstrained_unread",
                f"reverse_dc='unconstrained' is read only by reverse_sampling_mode in "
                f"{sorted(UNCONSTRAINABLE_REVERSE_MODES)}; under {reverse_mode!r} the "
                "control would still be data-consistent or would differ only at its last step."
            )
        if resolved.dc_trust != "measured":
            raise ReversePhysicsError(
                "unconstrained_trust",
                f"reverse_dc='unconstrained' writes no data consistency, so "
                f"reverse_dc_trust={resolved.dc_trust!r} would be unread."
            )
    engaged = [
        REVERSE_PHYSICS_KEYS[name]
        for name, off in (
            ("decay_envelope", "off"),
            ("projection", "none"),
            ("dc_trust", "measured"),
            ("noise_order", "before_bound"),
        )
        if getattr(resolved, name) != off
    ]
    if engaged and reverse_mode not in HOOKED_REVERSE_MODES:
        raise ReversePhysicsError(
            "hooks_unread",
            f"{', '.join(engaged)} {'is' if len(engaged) == 1 else 'are'} not read by "
            f"reverse_sampling_mode={reverse_mode!r}. Modes that read them: "
            f"{sorted(HOOKED_REVERSE_MODES)}."
        )
    if reverse_mode == HARD_PINNED_REVERSE_MODE and dc_method != "hard":
        raise ReversePhysicsError(
            "pinned_reads_no_dc",
            f"reverse_sampling_mode={HARD_PINNED_REVERSE_MODE!r} pins the measured lines to "
            f"the measurement and never reads dc_method={dc_method!r}; use "
            "'replace_freeze_dc' to run that data consistency in the same loop."
        )
    if resolved.dc_trust == "fitted_decay":
        if dc_method != "noise_adaptive":
            raise ReversePhysicsError(
                "trust_needs_noise_adaptive",
                "reverse_dc_trust='fitted_decay' sets the Wiener signal power of "
                f"dc_method='noise_adaptive'; this arm declares dc_method={dc_method!r}."
            )
        if resolved.decay_envelope == "off":
            raise ReversePhysicsError(
                "trust_needs_envelope",
                "reverse_dc_trust='fitted_decay' takes its signal power from the decay "
                "envelope; set reverse_decay_envelope to 'per_sample' or 'batch_pooled'."
            )
        if DECAY_ENVELOPE_SHAPES[resolved.decay_envelope][1] != LINE_ENVELOPE_AXIS:
            raise ReversePhysicsError(
                "trust_needs_line_envelope",
                "reverse_dc_trust='fitted_decay' builds a separable S(|k_line|) q(k_across) "
                "signal power from a line envelope; "
                f"reverse_decay_envelope={resolved.decay_envelope!r} "
                "fits shells of radial |k|. Use 'per_sample' or 'batch_pooled'."
            )
    return resolved


def resolve_reverse_physics_kwargs(
    reverse_mode: str, dc_method: str, model_kwargs: dict[str, object]
) -> ReversePhysics:
    """:func:`resolve_reverse_physics` over the ``model_kwargs`` spelling of the keys."""
    if (
        reverse_mode == UNBOUNDED_REVERSE_MODE
        and "reverse_clip_ratio" in model_kwargs
        and (model_kwargs.get("reverse_integrity_check") or "off") == "off"
    ):
        raise ValueError(
            f"reverse_clip_ratio is not read by reverse_sampling_mode={UNBOUNDED_REVERSE_MODE!r}, "
            "whose loop applies no magnitude bound. Remove it, or use 'additive_normalized' "
            "for the bounded additive loop."
        )
    if model_kwargs.get("reverse_dc") == "unconstrained" and model_kwargs.get(
        "dc_passthrough_center_size"
    ):
        raise ValueError(
            "reverse_dc='unconstrained' with dc_passthrough_center_size pins the centre "
            "patch to the measurement after the loop; drop one of them."
        )
    noise_key = REVERSE_PHYSICS_KEYS["noise_order"]
    if noise_key in model_kwargs and float(model_kwargs.get("sampler_sigma") or 0.0) == 0.0:
        raise ValueError(
            f"{noise_key} changes nothing at sampler_sigma=0: no reverse-step noise is "
            "injected. Remove it, or set model.model_kwargs.sampler_sigma > 0."
        )
    return resolve_reverse_physics(
        reverse_mode,
        dc_method,
        **{field: model_kwargs.get(key) for field, key in REVERSE_PHYSICS_KEYS.items()},
    )


__all__ = [
    "ReversePhysics",
    "ReversePhysicsError",
    "resolve_reverse_physics",
    "resolve_reverse_physics_kwargs",
]

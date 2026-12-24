"""Planted model mutations for construct/reverse_physics: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/reverse_physics"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    "unknown_envelope_accepted": (
        "bad_value_refuses",
        "    case EnvBad{}:\n      True{}\n\ndef env_on",
        "    case EnvBad{}:\n      False{}\n\ndef env_on",
    ),
    "hooks_read_under_any_mode": (
        "hooks_need_a_hooked_mode",
        "stop(both(engaged(env, proj, trust, noise), flip(hooked(m))), HooksUnread{},",
        "stop(False{}, HooksUnread{},",
    ),
    "radius_read_under_any_mode": (
        "radius_only_under_support",
        "        case Engaged{}:\n          RadiusUnread{}",
        "        case Engaged{}:\n          rest",
    ),
    "missing_radius_defaulted": (
        "support_needs_radius",
        "        case Default{}:\n          RadiusMissing{}",
        "        case Default{}:\n          rest",
    ),
    "unconstrained_read_under_any_mode": (
        "unconstrained_only_where_read",
        "stop(both(moved(rdc), flip(unconstrainable(m))), UnconstrainedUnread{},",
        "stop(False{}, UnconstrainedUnread{},",
    ),
    "observed_read_under_any_mode": (
        "observed_only_where_read",
        "stop(both(moved(obs), flip(unconstrainable(m))), ObservedUnread{},",
        "stop(False{}, ObservedUnread{},",
    ),
    "inert_observed_accepted": (
        "observed_inert_under_hard_dc",
        "stop(both(moved(obs), both(is_hard(dc), flip(moved(rdc)))), ObservedInert{},",
        "stop(False{}, ObservedInert{},",
    ),
    "dc_none_under_per_step": (
        "dc_none_only_unconstrained",
        "stop(both(no_dc(dc), flip(moved(rdc))), DcNoneConstrained{},",
        "stop(False{}, DcNoneConstrained{},",
    ),
    "pinned_loop_takes_any_dc": (
        "pinned_mode_needs_hard_dc",
        "stop(both(pinned(m), flip(is_hard(dc))), PinnedReadsNoDc{},",
        "stop(False{}, PinnedReadsNoDc{},",
    ),
    "fitted_trust_under_any_dc": (
        "fitted_trust_needs_noise_adaptive_line_envelope",
        "stop(both(moved(trust), flip(noise_adaptive(dc))), TrustNeedsNoiseAdaptive{},",
        "stop(False{}, TrustNeedsNoiseAdaptive{},",
    ),
    "fitted_trust_on_radial_envelope": (
        "fitted_trust_needs_noise_adaptive_line_envelope",
        "stop(both(moved(trust), env_radial(env)), TrustNeedsLineEnvelope{},",
        "stop(False{}, TrustNeedsLineEnvelope{},",
    ),
}

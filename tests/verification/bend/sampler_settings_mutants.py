"""Planted model mutations for construct/sampler_settings: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/sampler_settings"

_UNSET = "    case LsUnset{}:\n      Raised{}\n"
_COLD_NOISE = "        case NoiseRefused{}:\n          Raised{}\n"
_OTHER_NOISE = "    case NoiseRefused{}:\n      Raised{}\n"
_OTHER_SIGMA = "    case HasNoise{+w}:\n      Raised{}\n"
_BASE_REST = "Sent{dw}, Sent{st}, NotSent{}"
_EACH = "each_kwarg_carries_its_own_setting"
_SHARED = "another_sampler_gets_only_the_shared_kwargs"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "a_setting_is_dropped": (_EACH, "Sent{ra}, Sent{fz}", "NotSent{}, Sent{fz}"),
    "refine_alpha_forwarded_as_freeze_from_acceleration": (
        _EACH,
        "Sent{ra}, Sent{fz}",
        "Sent{fz}, Sent{ra}",
    ),
    "dc_weight_forwarded_as_dc_method": (
        _EACH,
        "Sent{dw}, Sent{st}, Sent{mo}",
        "Sent{dm}, Sent{st}, Sent{mo}",
    ),
    "physics_fields_swapped": (_EACH, "Sent{de}, Sent{pr}", "Sent{pr}, Sent{de}"),
    "direct_setting_read_from_its_neighbour": (
        _EACH,
        "Sent{ma}, Sent{cf}, Sent{dm}, Sent{dw}, Sent{st}, Sent{mo}",
        "Sent{cf}, Sent{cf}, Sent{dm}, Sent{dw}, Sent{st}, Sent{mo}",
    ),
    "a_non_default_value_is_replaced_by_the_default": (
        _EACH,
        "Sent{cr}",
        "Sent{Dflt{}}",
    ),
    # An absent setting is defaulted instead of refused (owner decision 2026-11-26).
    "absent_shared_setting_defaulted_for_cold_mri": (
        "an_absent_shared_setting_refuses_every_sampler",
        "        case SharedAbsent{}:\n          Raised{}\n        case ColdAbsent{}:\n          Raised{}",
        "        case SharedAbsent{}:\n          cold(g, ls, nz)\n        case ColdAbsent{}:\n          Raised{}",
    ),
    "absent_shared_setting_defaulted_for_another_sampler": (
        "an_absent_shared_setting_refuses_every_sampler",
        "        case SharedAbsent{}:\n          Raised{}\n        case ColdAbsent{}:\n          other(g, nz)",
        "        case SharedAbsent{}:\n          other(g, nz)\n        case ColdAbsent{}:\n          other(g, nz)",
    ),
    "absent_cold_only_setting_defaulted": (
        "an_absent_cold_only_setting_refuses_cold_mri",
        "        case ColdAbsent{}:\n          Raised{}\n    case OtherSampler{}:",
        "        case ColdAbsent{}:\n          cold(g, ls, nz)\n    case OtherSampler{}:",
    ),
    "absent_cold_only_setting_refuses_another_sampler": (
        "an_absent_cold_only_setting_does_not_refuse_another_sampler",
        "        case ColdAbsent{}:\n          other(g, nz)",
        "        case ColdAbsent{}:\n          Raised{}",
    ),
    "log_scaled_value_replaced": (
        _EACH,
        "Built{cold_kw(g, Sent{l}, Sent{w})}",
        "Built{cold_kw(g, Sent{Dflt{}}, Sent{w})}",
    ),
    "log_scaled_refusal_removed": (
        "an_unset_kspace_log_scaled_refuses",
        _UNSET,
        "    case LsUnset{}:\n      Built{cold_kw(g, NotSent{}, NotSent{})}\n",
    ),
    "noise_kwarg_forwarded_unconditionally": (
        "the_noise_kwarg_is_sent_only_with_a_noise_sigma",
        "Built{cold_kw(g, Sent{l}, NotSent{})}",
        "Built{cold_kw(g, Sent{l}, Sent{Dflt{}})}",
    ),
    "noise_kwarg_dropped_when_supplied": (
        _EACH,
        "Built{cold_kw(g, Sent{l}, Sent{w})}",
        "Built{cold_kw(g, Sent{l}, NotSent{})}",
    ),
    "noise_value_replaced_by_the_default": (
        _EACH,
        "Built{cold_kw(g, Sent{l}, Sent{w})}",
        "Built{cold_kw(g, Sent{l}, Sent{Dflt{}})}",
    ),
    "refused_noise_source_builds": (
        "a_refused_noise_source_refuses",
        _COLD_NOISE,
        "        case NoiseRefused{}:\n          Built{cold_kw(g, Sent{l}, NotSent{})}\n",
    ),
    "refused_noise_source_builds_another_sampler": (
        "a_refused_noise_source_refuses",
        _OTHER_NOISE,
        "    case NoiseRefused{}:\n      Built{base_kw(g)}\n",
    ),
    "noise_sigma_accepted_by_another_sampler": (
        "a_noise_sigma_never_reaches_another_sampler",
        _OTHER_SIGMA,
        "    case HasNoise{+w}:\n      Built{base_kw(g)}\n",
    ),
    "cold_only_kwarg_leaks_to_another_sampler": (
        _SHARED,
        _BASE_REST,
        "Sent{dw}, Sent{st}, Sent{mo}",
    ),
    "shared_kwarg_withheld_from_another_sampler": (
        _SHARED,
        _BASE_REST,
        "NotSent{}, Sent{st}, NotSent{}",
    ),
}

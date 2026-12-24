"""Planted model mutations for construct/network_seat: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/network_seat"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "log_compress_on_any_backbone": (
        "bent_units_need_kspace_features",
        "take(Bool.and(lc, Bool.not(Bool.and(p, host(b)))), LogcBackbone{}",
        "take(False{}, LogcBackbone{}",
    ),
    "log_compressed_twice": (
        "one_change_of_units",
        "take(Bool.and(lc, ld), LogcLoader{}",
        "take(False{}, LogcLoader{}",
    ),
    "unknown_units_read_as_none": (
        "unknown_units_refuse",
        "    case UUnknown{}:\n      [UnknownUnits{}]",
        "    case UUnknown{}:\n      []",
    ),
    "bent_modulus_in_image_domain": (
        "bent_units_need_kspace_features",
        "take(Bool.and(compressing(u), Bool.not(p)), BentNotPure{}",
        "take(False{}, BentNotPure{}",
    ),
    "units_without_sigma": (
        "units_need_sigma",
        "take(Bool.not(s), NoSigma{}",
        "take(False{}, NoSigma{}",
    ),
    "units_with_sigma_refused": (
        "admitted_is_built",
        "take(Bool.not(s), NoSigma{}",
        "take(True{}, NoSigma{}",
    ),
    "units_and_log_compress": (
        "one_change_of_units",
        "take(lc, TwoOwners{}",
        "take(False{}, TwoOwners{}",
    ),
    "units_on_loader_log": (
        "one_change_of_units",
        "take(ld, LoaderLog{}",
        "take(False{}, LoaderLog{}",
    ),
    "units_without_a_bridge": (
        "units_read_only_through_the_seat",
        "pick(Bool.and(un, p), [NoBridge{}]",
        "pick(False{}, [NoBridge{}]",
    ),
    "units_on_a_solver": (
        "units_read_only_through_the_seat",
        "pick(so, [Solver{}]",
        "pick(False{}, [Solver{}]",
    ),
    "units_on_a_raw_reader": (
        "units_read_only_through_the_seat",
        "pick(ra, [RawReader{}]",
        "pick(False{}, [RawReader{}]",
    ),
    "units_on_a_score_prior": (
        "units_read_only_through_the_seat",
        "pick(sc, [ScorePrior{}]",
        "pick(False{}, [ScorePrior{}]",
    ),
    "bent_modulus_on_a_token_backbone": (
        "bent_units_need_kspace_features",
        "pick(Bool.and(compressing(u), Bool.not(fe)), [BentBackbone{}]",
        "pick(False{}, [BentBackbone{}]",
    ),
    "image_seat_dropped": (
        "image_seat_iff_not_pure",
        "    case False{}:\n      [SImage{}]",
        "    case False{}:\n      []",
    ),
    "log1p_seat_dropped": (
        "each_declared_change_is_a_seat",
        "        case True{}:\n          [SLog1p{}]",
        "        case True{}:\n          []",
    ),
    "unit_seat_dropped": (
        "each_declared_change_is_a_seat",
        "    case UNoise{}:\n      SNoise{} <> rest",
        "    case UNoise{}:\n      rest",
    ),
    "unit_seat_twice": (
        "no_seat_twice",
        "    case ULog1p{}:\n      SNoiseLog1p{} <> rest",
        "    case ULog1p{}:\n      SNoiseLog1p{} <> SNoiseLog1p{} <> rest",
    ),
    "undeclared_falls_to_a_noise_seat": (
        "undeclared_is_linear",
        "    case UNone{}:\n      rest\n    case UNoise{}:",
        "    case UNone{}:\n      SNoise{} <> rest\n    case UNoise{}:",
    ),
}

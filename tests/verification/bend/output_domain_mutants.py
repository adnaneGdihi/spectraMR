"""Planted model mutations for dispatch/output_domain: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/output_domain"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # C6: resolve_output_domain.
    "declaration_ignored": (
        "declared_output_is_built",
        "    case Says{+d}:\n      Decided{d, Declared{}}",
        "    case Says{+d}:\n      registered(r, lk, li, recon, serves, coil_img)",
    ),
    "declaration_tier_lost": (
        "declared_output_is_built",
        "Decided{d, Declared{}}",
        "Decided{d, Registered{}}",
    ),
    "registry_outranks_declaration": (
        "registry_decides_only_when_undeclared",
        "    case Says{+d}:\n      Decided{d, Declared{}}",
        "    case Says{+d}:\n      match r:\n        case Registers{+e}:\n"
        "          Decided{e, Registered{}}\n        case Absent{}:\n"
        "          Decided{d, Declared{}}\n        case Ambiguous{}:\n"
        "          Decided{d, Declared{}}",
    ),
    "registry_ignored": (
        "registry_decides_only_when_undeclared",
        "    case Registers{+d}:\n      Decided{d, Registered{}}",
        "    case Registers{+d}:\n      fallback(lk, li, recon, serves, coil_img)",
    ),
    # The resolver before this law set: an unknown target_domain fell through.
    "unknown_falls_through": (
        "unknown_domain_refused",
        "    case Unknown{}:\n      Refused{}",
        "    case Unknown{}:\n      registered(r, lk, li, recon, serves, coil_img)",
    ),
    "unknown_falls_to_default": (
        "unknown_domain_refused",
        "    case Unknown{}:\n      Refused{}",
        "    case Unknown{}:\n      Decided{Image{}, Default{}}",
    ),
    # The #986 shape: the loss domain read as a tier.
    "loss_domain_decides": (
        "loss_domain_never_decides",
        "    case Undeclared{}:\n      registered(r, lk, li, recon, serves, coil_img)",
        "    case Undeclared{}:\n      match l:\n        case LossSays{+e}:\n"
        "          Decided{e, Listed{}}\n        case NoLoss{}:\n"
        "          registered(r, lk, li, recon, serves, coil_img)\n"
        "        case LossOther{}:\n          registered(r, lk, li, recon, serves, coil_img)",
    ),
    # An ambiguous registration is an open owner decision (the law set's Scope), so only the
    # refinement law pins today's abstention.
    "ambiguous_registration_taken_as_image": (
        "model_is_spec",
        "    case Ambiguous{}:\n      fallback(lk, li, recon, serves, coil_img)",
        "    case Ambiguous{}:\n      Decided{Image{}, Registered{}}",
    ),
    "kspace_table_ignored": (
        "unregistered_model_falls_to_the_tables",
        "      Decided{Kspace{}, Listed{}}",
        "      loader(serves, coil_img)",
    ),
    "image_table_ignored": (
        "unregistered_model_falls_to_the_tables",
        "        case True{}:\n          Decided{Image{}, Listed{}}",
        "        case True{}:\n          Decided{Image{}, Default{}}",
    ),
    "physics_flag_ignored": (
        "unregistered_model_falls_to_the_tables",
        "              Decided{Kspace{}, PhysicsRecon{}}",
        "              loader(serves, coil_img)",
    ),
    "kspace_loader_falls_to_default": (
        "unregistered_model_falls_to_the_tables",
        "    case True{}:\n      Decided{Kspace{}, LoaderServes{}}",
        "    case True{}:\n      Decided{Image{}, Default{}}",
    ),
    "image_coil_mode_falls_to_default": (
        "unregistered_model_falls_to_the_tables",
        "        case True{}:\n          Decided{Image{}, LoaderServes{}}",
        "        case True{}:\n          Decided{Image{}, Default{}}",
    ),
    "default_is_kspace": (
        "default_only_when_nothing_decides",
        "        case False{}:\n          Decided{Image{}, Default{}}",
        "        case False{}:\n          Decided{Kspace{}, Default{}}",
    ),
}

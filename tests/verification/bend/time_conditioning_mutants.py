"""Planted model mutations for construct/time_conditioning: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/time_conditioning"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "t_withheld_from_a_reader": (
        "t_reaches_a_backbone_that_reads_it",
        "    case True{}:\n      Delivered{}",
        "    case True{}:\n      Withheld{}",
    ),
    "t_sent_to_a_mask_reader": (
        "t_withheld_from_a_backbone_that_does_not_read_it",
        "        case True{}:\n          Withheld{}",
        "        case True{}:\n          Delivered{}",
    ),
    "rung_blind_admitted": (
        "a_rung_blind_backbone_is_refused",
        "        case False{}:\n          RungBlind{}",
        "        case False{}:\n          Withheld{}",
    ),
    "no_contrast_conditions": (
        "no_contrast_conditions_on_nothing",
        "    case False{}:\n      Off{}",
        "    case False{}:\n      Embeds{}",
    ),
    "stray_index_dropped": (
        "stray_contrast_idx_raises",
        "    case True{}:\n      StrayIndex{}",
        "    case True{}:\n      Off{}",
    ),
    "one_contrast_embeds": (
        "one_contrast_is_refused",
        "    case OneContrast{}:\n      TooFew{}",
        "    case OneContrast{}:\n      embeds(has)",
    ),
    "contrast_read_ignored": (
        "embedding_iff_two_contrasts_read",
        "        case True{}:\n          embeds(has)",
        "        case True{}:\n          blind(chain)",
    ),
    "missing_index_unconditioned": (
        "missing_contrast_idx_raises",
        "    case False{}:\n      NoIndex{}",
        "    case False{}:\n      Off{}",
    ),
    "chain_blind_admitted": (
        "a_contrast_blind_backbone_never_embeds",
        "    case True{}:\n      ChainBlind{}",
        "    case True{}:\n      Ignored{}",
    ),
    "blind_trunk_embeds": (
        "a_contrast_blind_backbone_never_embeds",
        "    case False{}:\n      Ignored{}",
        "    case False{}:\n      Embeds{}",
    ),
    "forward_index_scaled_wrong": (
        "training_labels_each_step_with_its_rung",
        "(t * l / tm1 : U32)",
        "(t * tm1 / l : U32)",
    ),
    "inverse_rounds_down": (
        "training_and_sampler_agree_on_the_ladder",
        "pick(U32.is_lt(den, r2), up,",
        "pick(False{}, up,",
    ),
    "undeclared_sampled_at_zero": (
        "an_undeclared_rung_is_not_sampled",
        "    case None{}:\n      NotDeclared{}",
        "    case None{}:\n      At{0}",
    ),
    "unrealised_snaps": (
        "an_unrealised_rung_refuses",
        "At{t}, Unrealised{})",
        "At{t}, At{t})",
    ),
}

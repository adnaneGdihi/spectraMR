"""The ``DatasetIndex`` options of one M4Raw split, derived from config alone.

Native-free on purpose, like :mod:`spectramr.data.plane_spec.dataset_options`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.target_composition_rules import ALL_OTHER_REPS
from spectramr.data.chain.normalization_plan import dataset_normalization_options
from spectramr.data.plane_spec.coil_plan import CoilPlan, loader_mode_of
from spectramr.data.plane_spec.m4raw_input_repetition import validate_input_repetition
from spectramr.data.plane_spec.m4raw_modes import (
    _SINGLE_REP_SPLIT_MODES,
    SAME_REPETITION_MODE,
    emits_alternate_input,
    publishes_noise_covariance,
)
from spectramr.data.precision import PrecisionPlan, precision_options


def m4raw_pairing_kwargs(pairing: Any) -> dict[str, Any]:
    """The cross-contrast source/target choice; the schema refuses it off this route."""
    kwargs: dict[str, Any] = {"source_contrast": pairing.cross_contrast_source}
    if pairing.cross_contrast_targets is not None:
        kwargs["target_contrasts"] = tuple(pairing.cross_contrast_targets)
    if pairing.stacked_combine != "joint":
        kwargs["stacked_combine"] = pairing.stacked_combine
    return kwargs


def m4raw_split(
    data: Any,
    *,
    validation: bool,
    run_seed: int | None,
    coil_plan: CoilPlan,
    roots: Mapping[str, Any],
    num_virtual_coils: int = 4,
) -> dict[str, Any]:
    """One side of the M4Raw split: the owner's constructor kwargs, from config alone.

    The one owner: the instantiator and the spec both call it. ``roots`` maps ``coil_maps_root``,
    ``nex_shift_root`` and ``noise_covariance_root`` to the path the caller resolved (the spec
    passes the raw config, since only presence matters there); the training split leaves the
    registration store out where its target is one repetition.
    """
    target = data.target_mode
    val_target = data.val_target_mode or target
    emit_target_alt = val_target == ALL_OTHER_REPS
    if emit_target_alt:
        val_target = "rep_pair"
    train_registers = target not in _SINGLE_REP_SPLIT_MODES and target != SAME_REPETITION_MODE
    gated = validation or train_registers
    acquisition = getattr(data, "acquisition", None)
    whitening = data.coils.whitening
    kw = {
        **dataset_normalization_options(data.processing),
        "use_repetitions": True if data.use_repetitions is None else bool(data.use_repetitions),
        "coil_processing_mode": coil_plan.loader_mode("m4raw"),
        "num_virtual_coils": num_virtual_coils,
        "single_contrast": data.pairing.single_contrast,
        "source_layout": data.pairing.source_layout,
        **m4raw_pairing_kwargs(data.pairing),
        "target_mode": val_target if validation else target,
        "r2r_covariance_source": data.r2r_covariance_source,
        "r2r_whitening": data.r2r_whitening,
        # The knob is shared with the other split; a split target refuses it, so it is left off there.
        "emit_alternate_input": data.emit_alternate_input
        and (val_target if validation else target) not in _SINGLE_REP_SPLIT_MODES,
        "n2n_pairing": data.n2n_pairing,
        "nex_target_exclude_input": data.nex_target_exclude_input,
        "nex_fallback": data.nex_fallback,
        "nex_registration": data.nex_registration if gated else "none",
        "nex_shift_root": roots["nex_shift_root"] if gated else None,
        "nex_shifts_missing": data.nex_shifts_missing,
        "slice_level_records": data.slice_level_records,
        "coil_maps_root": roots["coil_maps_root"],
        "coil_maps_missing": data.coil_maps_missing,
        "coil_maps_recipe": data.coil_maps_recipe,
        "coil_maps_acs_size": data.coil_maps_acs_size,
        "noise_fit_support_policy": data.noise_fit_support_policy,
        "noise_covariance_root": roots["noise_covariance_root"],
        "noise_covariance_missing": data.noise_covariance_missing,
        "publish_noise_covariance": whitening.enabled and whitening.source == "scan",
        "input_repetition": "first" if validation else data.input_repetition,
        "phase_encode_axis": None if acquisition is None else acquisition.phase_encode_axis,
        "pair_seed": None if validation else run_seed,
        "substitute_unreadable_groups": not validation,
        "emit_heldout_repetitions": validation and data.emit_heldout_repetitions,
        "emit_target_alt": validation and emit_target_alt,
    }
    # The keys each side's constructor call omits; the owner's defaults stand in for them.
    if validation:
        for k in ("n2n_pairing", "pair_seed", "substitute_unreadable_groups"):
            del kw[k]
    else:
        for k in ("emit_heldout_repetitions", "emit_target_alt"):
            del kw[k]
    return kw


def m4raw_unserved(kw: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The options a plane M4Raw dataset does not serve yet, as ``(name, value)`` in the shell's
    order. The shell refuses them at construction; the spec refuses them at build."""
    target = kw["target_mode"]
    publishes = publishes_noise_covariance(
        kw["publish_noise_covariance"], target, kw["r2r_covariance_source"], kw["r2r_whitening"]
    )
    cross = not kw["single_contrast"]
    pe_rss = kw["phase_encode_axis"] is not None and loader_mode_of(kw) == "rss"
    unread = [n for n, hit in (("publish_noise_covariance", publishes), ("phase_encode_axis", pe_rss)) if hit]
    unserved = {
        "cross_contrast_unread": (cross and bool(unread), unread[0] if unread else None),
        "nullspace_maps_estimate": (
            target == "nullspace_r2r" and kw["coil_maps_root"] is None,
            target,
        ),
        "nex_shifts_missing": (
            kw["nex_registration"] != "none"
            and kw["nex_shift_root"] is not None
            and kw["nex_shifts_missing"] == "estimate",
            kw["nex_shifts_missing"],
        ),
        "coil_maps_missing": (
            kw["coil_maps_root"] is not None and kw["coil_maps_missing"] != "raise",
            kw["coil_maps_missing"],
        ),
        # A self-calibrated split publishes its fit, so `publishes` covers it.
        "noise_covariance_fit": (publishes and kw["noise_covariance_root"] is None, "published"),
    }
    return [(k, v) for k, (hit, v) in unserved.items() if hit]


def m4raw_options(
    kw: Mapping[str, Any],
    *,
    precision: PrecisionPlan,
    vendor_map: Mapping[str, int] | None = None,
) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of one M4Raw split, from its constructor kwargs. The shell and
    the spec both call it; the order and the values are the index's (its digest depends on them).
    ``vendor_map``: ``data.multi_contrast.vendor_map``; non-empty turns ``vendor_ids`` on."""
    input_repetition = validate_input_repetition(
        kw["input_repetition"],
        target_mode=kw["target_mode"],
        use_repetitions=bool(kw["use_repetitions"]),
        single_contrast=kw["single_contrast"],
        nex_target_exclude_input=bool(kw["nex_target_exclude_input"]),
        has_coil_maps=kw["coil_maps_root"] is not None,
        n2n_pairing=kw.get("n2n_pairing"),
    )
    random = input_repetition == "random"
    draws = random and kw["target_mode"] in ("rep_pair", SAME_REPETITION_MODE)
    options: list[tuple[str, Any]] = [
        ("use_repetitions", bool(kw["use_repetitions"])),
        ("target_mode", kw["target_mode"]),
        ("nex_target_exclude_input", bool(kw["nex_target_exclude_input"])),
        ("nex_fallback", kw["nex_fallback"]),
        ("coil_processing_mode", loader_mode_of(kw)),
        (
            "emit_alternate_input",
            bool(emits_alternate_input(kw["emit_alternate_input"], kw["target_mode"])),
        ),
        ("emit_heldout_repetitions", bool(kw.get("emit_heldout_repetitions", False))),
        ("emit_target_alt", bool(kw.get("emit_target_alt", False))),
        ("repetition_stack", kw.get("n2n_pairing") is not None),
        *precision_options(precision),
    ]
    if kw["phase_encode_axis"] is not None and loader_mode_of(kw) == "rss":
        options.append(("phase_encode_axis", int(kw["phase_encode_axis"])))
    if random:
        pair_seed = int(kw.get("pair_seed")) if draws else None
        options += [("input_repetition", "random"), ("pair_seed", pair_seed)]
    if kw["coil_maps_root"] is not None:
        options.append(("coil_maps", True))
    if kw["nex_registration"] != "none":
        options.append(("nex_registration", kw["nex_registration"]))
        if kw["nex_shift_root"] is None:  # no store declared: the shifts are estimated per group
            options.append(("nex_shifts", "estimate"))
    if kw.get("substitute_unreadable_groups", False):
        options.append(("substitute_unreadable_groups", True))
    if not kw["single_contrast"]:
        options.append(("source_layout", kw["source_layout"]))
        if kw.get("stacked_combine", "joint") != "joint":
            options.append(("stacked_combine", kw["stacked_combine"]))
    if vendor_map:
        options.append(("vendor_ids", True))
    return options

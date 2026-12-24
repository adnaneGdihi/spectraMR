"""Whether the k-space line saliency diagnostic may run on an arm, and why not.

Two pure functions of plain values (no torch, no config objects, no I/O), so each can be
modelled and proved on its own: :func:`kspace_line_saliency_admissibility` decides from
the run's settings and the strategy's declared forward kind, at launch;
:func:`kspace_line_saliency_batch_admissibility` decides from what a test slice carries.
The adapter from the settings is ``kspace_line_saliency_settings.kspace_line_saliency_admission``.

The diagnostic perturbs one phase-encode line of the measurement and its mask bit, runs
the strategy's own validation reconstruction on the perturbed copies and scores them.
That is meaningful only when the reconstruction reads the measurement the diagnostic
perturbs, is deterministic, and nothing between the loader and the scorer (adapters, a
Monte-Carlo estimator, a coil-manifold projection, a compiled graph) changes per copy.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FORWARD_KINDS",
    "REASONS",
    "Admission",
    "batch_refusal",
    "kspace_line_saliency_admissibility",
    "kspace_line_saliency_batch_admissibility",
]

#: Values of ``BaseTrainingStrategy.kspace_line_saliency_forward``.
FORWARD_KINDS: frozenset[str] = frozenset({"undeclared", "single", "sampler"})

#: One reason per refused shape, keyed for the differential tests; each names its cause.
REASONS: dict[str, str] = {
    "world_size": "the world size must be at least 1",
    "sanity_check": "a sanity-check run skips the held-out test pass",
    "no_test_set": "the arm declares no held-out test set (data.source.test_index_path)",
    "test_pass_infer": (
        "data.source.test_pass=infer scores the test set only under `spectramr infer "
        "--test-split`; pass the knob there with -O"
    ),
    "multi_rank": (
        "a sharded test pass splits a volume's slices across ranks; launch with nproc_per_node=1"
    ),
    "forward_unknown": "the strategy's kspace_line_saliency_forward is not one of FORWARD_KINDS",
    "strategy_undeclared": (
        "the strategy declares no (k-space, mask) -> reconstruction seam "
        "(kspace_line_saliency_forward is 'undeclared')"
    ),
    "sampler_seam_absent": (
        "the strategy samples, but not through the cold-diffusion k-space branch whose rung "
        "measurement and mask the diagnostic perturbs (a latent, score-SDE or graph sampler)"
    ),
    "ensemble": (
        "validation.sampling.ensemble_samples > 1 scores a member mean, not one reconstruction"
    ),
    "full_coil_reference": (
        "data.coils.eval_keep_reference=full scores against a full-coil reference the "
        "saliency scoring frame does not model"
    ),
    "cascade_rung_off_ladder": (
        "logging.diagnostics.kspace_line_saliency.cascade_rung is not a validation.cascade level"
    ),
    "input_not_kspace": (
        "the loader does not serve k-space, so the network input is not the measurement "
        "the diagnostic perturbs"
    ),
    "axis_undeclared": "data.acquisition.phase_encode_axis is not declared",
    "axis_invalid": "data.acquisition.phase_encode_axis is not -1 or -2",
    "mask_direction_undeclared": (
        "undersampling.mask_direction is not declared, so no line mask is known"
    ),
    "mask_not_on_pe_axis": (
        "undersampling.mask_direction resolves to lines along the readout axis, not the "
        "phase-encode axis"
    ),
    "multislice": "data.multislice_enabled reshapes the input into slices inside the forward",
    "adapters": (
        "adapters.pre_model, post_model or pre_loss_target transform the tensors between "
        "the loader, the forward and the scorer"
    ),
    "recorrupted_inference": (
        "validation.scoring.recorrupted_inference scores a Monte-Carlo mean, not one forward"
    ),
    "coil_manifold_projection": (
        "validation.scoring.coil_manifold_projection projects the prediction before scoring"
    ),
    "compile": (
        "optimization.compile.enabled recompiles the generator for every perturbation "
        "chunk shape (and inductor fails on P100)"
    ),
    "mask_absent": "the test batch carries no sampling mask",
    "full_kspace_absent": "the test batch carries no fully sampled `kspace` to take lines from",
    "layout_mismatch": (
        "the input, the fully sampled k-space and the mask do not share the k-space plane"
    ),
    "not_a_line_mask": "the mask is not constant along the readout axis (not a line mask)",
    "rung_unusable": (
        "the cascade_rung's acceleration is not realised by the schedule, or realises the "
        "identity mask; declare another logging.diagnostics.kspace_line_saliency.cascade_rung"
    ),
    "nondeterministic": (
        "two reconstructions of the same input differ, or an unperturbed copy in a batch "
        "differs from the single-copy baseline (a draw, dropout or batch-shaped noise)"
    ),
    "addone_reference_mismatch": (
        "the batch's fully sampled k-space is not the measurement's own acquisition on the "
        "acquired lines (an M4Raw NEX-average target beside a one-repetition input), so "
        "add-one would insert another acquisition's line; drop-one still runs"
    ),
}


@dataclass(frozen=True)
class Admission:
    """The verdict; ``key`` indexes :data:`REASONS`.

    ``admitted=False``: ``key`` is the refusal. ``admitted=True, key=None``: drop-one and
    add-one both run. ``admitted=True, key="addone_reference_mismatch"``: drop-one only
    (the batch table's last row, the one partial admission).
    """

    admitted: bool
    key: str | None

    @property
    def reason(self) -> str | None:
        return None if self.key is None else REASONS[self.key]


_ADMIT = Admission(admitted=True, key=None)


def _refuse(key: str) -> Admission:
    return Admission(admitted=False, key=key)


def kspace_line_saliency_admissibility(
    *,
    world_size: int,
    sanity_check: bool,
    test_set_declared: bool,
    test_pass_infer: bool,
    validate_only: bool,
    forward_kind: str,
    sampler_line_seam: bool,
    ensemble: bool,
    full_coil_reference: bool,
    cascade_rung_on_ladder: bool,
    loader_serves_kspace: bool,
    phase_encode_axis: int | None,
    mask_line_dim: int | None,
    multislice: bool,
    adapters: bool,
    recorrupted_inference: bool,
    coil_manifold_projection: bool,
    compile_: bool,
) -> Admission:
    """Admit or refuse at launch. The first matching row decides, in this order:

    1. ``world_size < 1`` -> ``world_size``
    2. ``sanity_check`` -> ``sanity_check``
    3. ``not test_set_declared`` -> ``no_test_set``
    4. ``test_pass_infer and not validate_only`` -> ``test_pass_infer``
    5. ``world_size > 1`` -> ``multi_rank``
    6. ``forward_kind not in FORWARD_KINDS`` -> ``forward_unknown``;
       ``'undeclared'`` -> ``strategy_undeclared``
    7. only when ``forward_kind == 'sampler'``, in order: ``not sampler_line_seam`` ->
       ``sampler_seam_absent``; ``ensemble`` -> ``ensemble``; ``full_coil_reference`` ->
       ``full_coil_reference``; ``not cascade_rung_on_ladder`` -> ``cascade_rung_off_ladder``
    8. ``not loader_serves_kspace`` -> ``input_not_kspace``
    9. ``phase_encode_axis is None`` -> ``axis_undeclared``;
       ``phase_encode_axis not in (-1, -2)`` -> ``axis_invalid``
    10. ``mask_line_dim is None`` -> ``mask_direction_undeclared``;
        ``mask_line_dim != phase_encode_axis`` -> ``mask_not_on_pe_axis``
    11. ``multislice`` -> ``multislice``
    12. ``adapters`` -> ``adapters``
    13. ``recorrupted_inference`` -> ``recorrupted_inference``
    14. ``coil_manifold_projection`` -> ``coil_manifold_projection``
    15. ``compile_`` -> ``compile``
    16. otherwise admitted (``single`` and ``sampler`` alike).

    ``mask_line_dim`` is the plane dimension the declared line mask indexes its lines
    along (``LINE_AXIS_DIM[line_axis_for(...)]``), or ``None`` when no direction is declared.
    The four sampler flags are read only under ``sampler``.
    """
    if world_size < 1:
        return _refuse("world_size")
    if sanity_check:
        return _refuse("sanity_check")
    if not test_set_declared:
        return _refuse("no_test_set")
    if test_pass_infer and not validate_only:
        return _refuse("test_pass_infer")
    if world_size > 1:
        return _refuse("multi_rank")
    if forward_kind not in FORWARD_KINDS:
        return _refuse("forward_unknown")
    if forward_kind == "undeclared":
        return _refuse("strategy_undeclared")
    if forward_kind == "sampler":
        for key, ok in (
            ("sampler_seam_absent", sampler_line_seam),
            ("ensemble", not ensemble),
            ("full_coil_reference", not full_coil_reference),
            ("cascade_rung_off_ladder", cascade_rung_on_ladder),
        ):
            if not ok:
                return _refuse(key)
    if not loader_serves_kspace:
        return _refuse("input_not_kspace")
    if phase_encode_axis is None:
        return _refuse("axis_undeclared")
    if isinstance(phase_encode_axis, bool) or phase_encode_axis not in (-1, -2):
        return _refuse("axis_invalid")
    if mask_line_dim is None:
        return _refuse("mask_direction_undeclared")
    if mask_line_dim != phase_encode_axis:
        return _refuse("mask_not_on_pe_axis")
    for key, on in (
        ("multislice", multislice),
        ("adapters", adapters),
        ("recorrupted_inference", recorrupted_inference),
        ("coil_manifold_projection", coil_manifold_projection),
        ("compile", compile_),
    ):
        if on:
            return _refuse(key)
    return _ADMIT


def kspace_line_saliency_batch_admissibility(
    *,
    mask_present: bool,
    full_kspace_present: bool,
    layouts_match: bool,
    line_mask: bool,
    rung_usable: bool,
    deterministic: bool,
    reference_matches: bool,
) -> Admission:
    """Admit or refuse a test slice, in this order: ``mask_absent``, ``full_kspace_absent``,
    ``layout_mismatch``, ``not_a_line_mask``, ``rung_unusable``, ``nondeterministic``
    (refusals), then ``addone_reference_mismatch`` (admitted, drop-one only); otherwise
    admitted.

    The flags are facts read off the batch and reconstructions of its first slice; a
    later flag is meaningful only when every earlier one holds. A single-forward strategy
    has no rung, so it passes ``rung_usable=True``.
    """
    for key, ok in (
        ("mask_absent", mask_present),
        ("full_kspace_absent", full_kspace_present),
        ("layout_mismatch", layouts_match),
        ("not_a_line_mask", line_mask),
        ("rung_unusable", rung_usable),
        ("nondeterministic", deterministic),
    ):
        if not ok:
            return _refuse(key)
    if not reference_matches:
        return Admission(admitted=True, key="addone_reference_mismatch")
    return _ADMIT


def batch_refusal(
    mask_present: bool = True,
    full_present: bool = True,
    layouts: bool = True,
    *,
    line_mask: bool = True,
    rung_usable: bool = True,
    deterministic: bool = True,
) -> str | None:
    """The batch table's refusal as the message a run raises, or ``None`` when admitted."""
    verdict = kspace_line_saliency_batch_admissibility(
        mask_present=mask_present,
        full_kspace_present=full_present,
        layouts_match=layouts,
        line_mask=line_mask,
        rung_usable=rung_usable,
        deterministic=deterministic,
        reference_matches=True,
    )
    if verdict.admitted:
        return None
    return f"logging.diagnostics.kspace_line_saliency: {verdict.reason}."

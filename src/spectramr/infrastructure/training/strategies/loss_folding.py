"""Shared builder-image-loss folding (the loss-SSOT seam, factored out).

The declarative ``losses.image_losses`` block is composed by ``LossBuilder`` into
``env.losses`` as bare ``name -> nn.Module`` (per-entry weight stripped). Strategies
that compute their objective *inline* (the "type-B" field strategies, and the GAN-
based cross-field arms) would otherwise leave that block an inert decoy (pitfall
#16). These two pure functions are the single home for folding it back on:

* :func:`declared_loss_weights` re-reads the stripped per-entry weights.
* :func:`fold_builder_image_losses` applies each builder module to the strategy's
  grad-carrying ``(pred, target)`` pair, honouring the ``loss_schedule`` curriculum
  overrides (``loop_state.loss_weight_overrides``) OVER the static weight, and skips
  the universal inline fidelity terms ``{l1, l2, mse}`` so the ubiquitous
  ``image_losses: [{l1, 1.0}]`` placeholder never double-counts.

Both ``ReconstructionTrainingStrategy`` (single-optimizer recon family) and
``FieldCocycleTranslationStrategy`` (two-optimizer GAN family) delegate here, so the
curriculum-aware folding behaviour is defined exactly once (SSOT, pitfall #12).
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.training.strategies.required_losses import required_losses_for
from spectramr.models.losses.weights import (
    LossWeightTable,
    build_loss_weight_table,
    canonical_loss_name,
    resolve_loss_weight,
)

# The universal inline fidelity terms every type-B strategy computes directly (and
# every mrixfields arm carries as a ``losses.image_losses: [{l1, 1.0}]`` placeholder).
# Skipped so adopting the seam never double-counts the inline term — only ADDED terms
# (hfen / ms_ssim / lpips / sobel_edge / ...) fold in.
#
# CANONICAL names only. This was previously matched against the RAW yaml name, so an arm
# spelling the same loss ``mae`` (a registry alias of ``l1``) sailed past the skip-list
# and got folded ON TOP of the L1 the strategy already computed inline — a silent
# double-count. Canonicalising closes that for every present and future alias.
_INLINE_MANAGED = frozenset({"l1", "l2"})


def inline_managed_with(*extra: str) -> frozenset[str]:
    """:data:`_INLINE_MANAGED` widened by a strategy's own inline term names.

    A strategy that computes a *registered* loss inline (the cocycle residual, the
    Bloch seg-consistency term, ...) must declare it here before that term may also
    appear in ``losses.image_losses`` — otherwise the fold would apply the module on
    top of the inline computation and double-count it.

    Declaring the term on the losses surface is what makes it curriculum-targetable:
    ``LossScheduleController`` resolves a rule's base weight through the loss-weight
    SSOT, which only sees ``losses.*``. A ``loss_schedule`` rule aimed at a term that
    lives solely in a ``training.<block>.*_weight`` field cannot be resolved and
    raises at the trigger iteration (CLAUDE.md #13b).
    """
    return _INLINE_MANAGED | frozenset(canonical_loss_name(n) for n in extra)


def declared_inline_losses(cls: type) -> frozenset[str] | None:
    """The ``inline_losses`` a strategy class declares, canonicalised: the one owner.

    Walks the MRO and returns the first declaration found in a class's OWN
    ``__dict__`` (``None`` values are "undeclared" and skipped). The fold skips
    exactly this set and the loss-ownership witness reads exactly this set, so a
    name the strategy neither computes nor folds cannot pass the audit. A strategy
    computes its ``required_losses`` itself, so they belong to the set.
    """
    for klass in cls.__mro__:
        declared = klass.__dict__.get("inline_losses")
        if declared is not None:
            required = required_losses_for(cls, None)
            return frozenset(canonical_loss_name(n) for n in (*declared, *required))
    return None


def inline_losses_for(cls: type, settings: Any) -> frozenset[str] | None:
    """:func:`declared_inline_losses` plus what ``cls`` computes inline under this config.

    A strategy whose objective depends on a knob declares it through a
    ``config_required_losses(settings)`` classmethod: a class-level entry would pass an arm
    that declares the loss under a setting where nothing reads it.
    """
    declared = declared_inline_losses(cls)
    if declared is None:
        return None
    return declared | required_losses_for(cls, settings).keys()


def fold_skip_set(cls: type) -> frozenset[str]:
    """:func:`declared_inline_losses` for a strategy that folds; raises when undeclared."""
    declared = declared_inline_losses(cls)
    if declared is None:
        raise TypeError(
            f"{cls.__name__} folds losses.image_losses but declares no inline_losses, so "
            "the names it computes itself are unknown."
        )
    return declared


def drop_inline(losses: dict[str, Any], cls: type) -> dict[str, Any]:
    """``losses`` without the names ``cls`` weighs inline, so a hand-off never counts them twice."""
    inline = fold_skip_set(cls)
    return {n: fn for n, fn in losses.items() if canonical_loss_name(n) not in inline}


def declared_folds_image_losses(cls: type) -> bool | None:
    """The nearest ``folds_image_losses`` declaration along the MRO, or None."""
    for klass in cls.__mro__:
        declared = klass.__dict__.get("folds_image_losses")
        if declared is not None:
            return bool(declared)
    return None


def declares_inline_objective(cls: type) -> bool:
    """True when an EMPTY built loss stack is this strategy's declared design.

    The two declarations answer this only together: a non-None ``inline_losses``
    says the strategy has stated which terms it computes itself, and a False
    ``folds_image_losses`` says it consumes none of the builder's modules. A
    strategy asserting both owns its whole objective, so a builder that produced
    nothing has not failed. Either reader returning None leaves the strategy
    UNDECLARED and therefore not exempt -- silence is not a claim of ownership
    (#1918), which is the distinction ``LossBuilder.validate()`` rests on. A strategy with
    ``required_losses`` always has an objective, and the builder makes none of them.
    """
    return declared_inline_losses(cls) is not None and (
        declared_folds_image_losses(cls) is False
        or bool(getattr(cls, "empty_loss_stack_is_design", False))
        or bool(required_losses_for(cls, None))
    )


#: The declarative loss lists ``LossBuilder`` builds into ``env.losses``.
LOSS_LISTS: tuple[str, ...] = ("image_losses", "kspace_losses", "complex_losses", "latent_losses")

# The methods whose override replaces the code a folded_loss_lists declaration describes.
#: The methods of the shared step; a class that redefines one does not run the plain step.
STEP_HOOKS = ("_compute_losses_impl", "_plan_step", "_step_engine")
#: The parts a strategy with its own objective gives the step engine (``InlineObjectiveMixin``).
STEP_PARTS = (
    "_own_terms",
    "_step_inputs",
    "_step_prediction",
    "_step_pair",
    "_step_computer",
)
_LOSS_CODE = (*STEP_HOOKS, "train_step")


def declared_folded_loss_lists(cls: type) -> frozenset[str] | None:
    """The nearest ``folded_loss_lists`` declaration along the MRO, or None.

    A declaration describes the loss code of the class that makes it, so a class that
    overrides a ``_LOSS_CODE`` method below it without declaring
    again is undeclared, not an heir to a claim about code it replaced.

    Raises:
        ValueError: the declaration names a list that does not exist, or contradicts
            the class's ``folds_image_losses`` about ``image_losses``.
    """
    for klass in cls.__mro__:
        declared = klass.__dict__.get("folded_loss_lists")
        if declared is None:
            if any(name in klass.__dict__ for name in _LOSS_CODE):
                return None
            continue
        unknown = sorted(set(declared) - set(LOSS_LISTS))
        if unknown:
            raise ValueError(f"{cls.__name__}.folded_loss_lists names unknown lists {unknown}")
        folds = declared_folds_image_losses(cls)
        if folds is not None and folds != ("image_losses" in declared):
            raise ValueError(
                f"{cls.__name__} declares folds_image_losses={folds} but folded_loss_lists="
                f"{sorted(declared)}: two declarations of one fact must agree"
            )
        return frozenset(declared)
    return None


def list_folding(cls: type) -> dict[str, bool | None]:
    """Per loss list: True folded, False dropped, None undeclared (unverified)."""
    declared = declared_folded_loss_lists(cls)
    if declared is not None:
        return {name: name in declared for name in LOSS_LISTS}
    image = declared_folds_image_losses(cls)
    return {name: image if name == "image_losses" else None for name in LOSS_LISTS}


def unreachable_losses(
    entries: Any,
    inline: frozenset[str],
    folding: dict[str, bool | None],
    is_registered: Any,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(lost, unverified)`` among declared ``(list, name)`` entries.

    An entry reaches when the strategy computes it inline, or when the strategy folds
    its list and the registry can build it. On a list whose folding is undeclared it
    is unverified, never passed; everything else is dropped at runtime.
    """
    lost: list[tuple[str, str]] = []
    unverified: list[tuple[str, str]] = []
    for list_name, raw in entries:
        if canonical_loss_name(str(raw)) in inline:
            continue
        folds = folding.get(list_name)
        if folds is None:
            unverified.append((list_name, str(raw)))
        elif not (folds and is_registered(str(raw))):
            lost.append((list_name, str(raw)))
    return lost, unverified


def unreachable_image_losses(
    names: Any,
    inline: frozenset[str],
    folds: bool,
    is_registered: Any,
) -> list[str]:
    """Declared image-loss names that reach the objective by neither route."""
    entries = [("image_losses", n) for n in names]
    lost, _ = unreachable_losses(entries, inline, {"image_losses": folds}, is_registered)
    return [raw for _, raw in lost]


def scheduled_overrides(obj: Any) -> dict[str, float]:
    """The live ``loss_schedule`` curriculum weights (``loop_state.loss_weight_overrides``).

    Single reader for the per-step ``{term: weight}`` map the ``LossScheduleController``
    publishes; empty ``{}`` when no schedule is active. Shared by every inline-folding
    strategy so the accessor is defined once (a rename of the SSOT field changes one
    place, not three).
    """
    return getattr(getattr(obj, "loop_state", None), "loss_weight_overrides", None) or {}


def declared_loss_weights(config: Any) -> dict[str, float]:
    """Map declarative loss name -> weight, via the loss-weight SSOT.

    This used to read the per-entry ``weight:`` straight off the YAML list — which made
    it the ONLY resolver treating that field as the real lambda while every other path
    treated it as a mere enable-gate and took the weight from ``lambda_<name>``. Same
    config, two different objectives depending on which strategy you landed in. It now
    delegates to :func:`~spectramr.models.losses.weights.build_loss_weight_table`, so the
    fold applies exactly the weight the rest of the system applies.

    Keys are canonical (``mse`` collapses onto ``l2``), which is also what closes the
    ``mae``-alias double-count hole in :data:`_INLINE_MANAGED`.
    """
    table = build_loss_weight_table(getattr(config, "losses", None))
    return {name: spec.weight for name, spec in table.items()}


def fold_weights(
    names: Any,
    inline: frozenset[str],
    table: LossWeightTable,
    scheduled: dict[str, float],
    iteration: int,
) -> list[tuple[str, float]]:
    """``(name, weight)`` for each builder module the fold applies, in order.

    A name computed inline is skipped. Every other name contributes the weight
    :func:`resolve_loss_weight` applies at ``iteration`` (schedule, enable flag,
    warm-up gate, declared weight), and is skipped only when that weight is zero.

    Raises:
        ValueError: a name has no declared or scheduled weight (the fold would add a
            term the arm never declared), or two names share a canonical name (one
            term would be counted twice).
    """
    plan: list[tuple[str, float]] = []
    seen: dict[str, str] = {}
    for name in names:
        canon = canonical_loss_name(name)
        if canon in inline:
            continue
        if canon in seen:
            raise ValueError(
                f"env.losses holds both {seen[canon]!r} and {name!r}, two spellings of "
                f"{canon!r}: folding both would count the term twice. Declare it once."
            )
        seen[canon] = name
        # Checked before the resolver, which would fall back to a schema default.
        if canon not in table and scheduled.get(canon, scheduled.get(name)) is None:
            raise ValueError(
                f"env.losses holds {name!r}, but no loss list or lambda declares a weight "
                f"for {canon!r}: folding it would add a term the arm does not declare."
            )
        weight = resolve_loss_weight(table, canon, scheduled=scheduled, iteration=iteration)
        if weight:
            plan.append((name, weight))
    return plan

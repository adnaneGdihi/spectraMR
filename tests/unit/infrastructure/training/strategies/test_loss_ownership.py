"""Loss ownership declared on the strategy class is pinned against the source (mrixfields review 2026-09-03).

A flag can lie: ``folds_image_losses`` says whether the other declared image
losses reach the objective, and the source is the only witness of that. Every
cohort strategy that overrides ``_compute_losses_impl`` either calls the parent
(``super()._compute_losses_impl``) or the fold (``_apply_builder_image_losses``)
-- then it folds -- or neither -- then it must say False. The same set of
strategies computes its inline L1 weight from the loss-weight table, one owner.
"""

from __future__ import annotations

import ast
import functools
import inspect
import pathlib
import re
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_folds_image_losses,
    declared_inline_losses,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.losses._legacy_weights import FOLDING_STRATEGIES
from tests.unit.infrastructure.training.strategies._inline_step import (
    inline_step,
    inline_strategy,
)
from tests.utils.weight_table_stub import weight_table

COHORT_MODES = (
    "doob_bridge",
    "confluence",
    "scattering_besov",
    "steerable_synthesis",
    "brenier_synthesis",
    "cross_field_translation",
    "bloch_synth",
    "ulf_redegrad_tta",
    "ulf_map",
    "ulf_dps",
    "recoverability_vib",
    "field_cold_diffusion",
    "cartoon_texture_safe",
    "monotone_field",
    "generative_refiner",
    "field_conditioned_inr",
    "heteroscedastic_ulf",
    "field_fno",
    "bloch_field",
    "field_wiener",
    "koopman_field",
    "field_flow",
    "field_bridge",
    "fisher_rao_geodesic",
    "field_guided_diffusion",
    "lora_modulation",
    "mccann_field_path",
    "field_cocycle",
)
L1_TABLE_READERS = (
    "scattering_besov",
    "steerable_synthesis",
    "brenier_synthesis",
    "ulf_redegrad_tta",
    "cartoon_texture_safe",
    "monotone_field",
    "field_conditioned_inr",
    "field_fno",
    "bloch_field",
    "field_wiener",
    "koopman_field",
    "fisher_rao_geodesic",
    "lora_modulation",
    "mccann_field_path",
    "recoverability_vib",
)

#: Every way a strategy routes the builder's ``losses.*_losses`` modules to its
#: objective. ONE owner (non-negotiable 17): both the mrixfields pin and the
#: computer-route pin below read this tuple, so teaching the vocabulary a new
#: route is a one-line change that widens both.
#:
#: Routes 4 and 5 were added 2026-09-07 (issue #1918). The pin previously knew
#: only 1-3 and so read the two diffusion strategies -- which reach the objective
#: through a unified loss computer and through a direct ``env.losses`` fold -- as
#: strategies that fold nothing. A truthful ``folds_image_losses = True`` on
#: either would have FAILED this pin, which is why the flags stayed undeclared
#: and 58 kspace_filling arms sat UNVERIFIED.
#: Route 4 alone, named: ``_reaches`` treats it differently from the other four
#: (it is a hand-off, not a fold), and referencing it by name rather than by
#: ``ROUTE_MARKERS[3]`` means reordering the tuple cannot silently re-aim the
#: drop-awareness at the wrong route.
_HANDOFF_MARKER = "losses_dict="

ROUTE_MARKERS = (
    "super()._compute_losses_impl",  # 1. delegate to the parent's builder path
    "_apply_builder_image_losses(",  # 2. the strategy's own fold call
    "fold_builder_image_losses(",  # 3. the shared fold helper
    _HANDOFF_MARKER,  # 4. forward env.losses to a unified loss computer
    "env_losses.items()",  # 5. iterate env.losses and accumulate weight * loss
    "unpaired_source_terms(",  # 6. the unpaired source-role fold
    "super()._step_computer(",  # 7. the inline step's fold, renamed
    "own_loss_computer(",  # 8. the inline step's hand-off to the strategy's computer
)

#: Loss computers that ACCEPT ``losses_dict`` and never read it. Route 4 is a
#: hand-off, so it only reaches the objective if the receiver folds; a computer
#: named here drops it on the floor, which makes the marker alone a false clear.
#: ONE owner (non-negotiable 17): ``_reaches`` consumes it and
#: ``test_every_dropping_computer_is_named`` below proves the set exact against
#: ``models/losses/computers/``, so a third dropper cannot appear unnamed.
DROPPING_COMPUTERS = frozenset({"UnifiedDisentangledLossComputer"})

#: Modes whose strategy reaches the objective by route 4 or 5. Kept apart from
#: ``COHORT_MODES`` deliberately: the two mrixfields-specific tests below
#: (inline-L1 detection, ``_declared_inline_l1_weight`` readers) encode
#: assumptions about that cohort's type-B strategies that do not hold here.
COMPUTER_ROUTE_MODES = ("diffusion", "x_diffusion")


def _reaches(src: str, _seen: frozenset[str] = frozenset()) -> bool:
    """True when the module source shows any route from the builder to the objective.

    Presence-in-source, so it is prose-satisfiable in BOTH directions now
    (memory: getsource-presence-pins-are-prose-satisfiable):

    * false GREEN -- a docstring quoting ``losses_dict=`` satisfies the marker
      without any code folding anything. Inherited from the three original
      markers, not widened by adding two more.
    * false RED -- new with drop-awareness: a class that really folds, whose
      prose merely *names* ``UnifiedMAELossComputer`` (say, a comment explaining
      why it does not use one), reads as a dropped hand-off and fails the pin.

    The pin's job is to catch a flag that contradicts an obviously absent route,
    not to prove reachability -- that is what the runtime observation in the
    strategy's own docstring, and ``test_masked_strategy.py``'s empirical probe
    of the two dropping computers, are for.
    """
    if any(m in src for m in ROUTE_MARKERS if m != _HANDOFF_MARKER):
        return True
    if _explicit_delegate_reaches(src, _seen):
        return True
    # Route 4 is a hand-off, not a fold: it reaches the objective only when the
    # receiver reads ``losses_dict``. Widened from ``losses_dict=losses_dict``
    # (3 of 24 call sites at dev) to ``losses_dict=`` (24 of 24) on 2026-09-08;
    # the naive widening alone would have CLEARED MaskedPretrainingStrategy,
    # which hands off to a computer that discards the dict.
    return _HANDOFF_MARKER in src and not any(d in src for d in DROPPING_COMPUTERS)


#: Route 1 named explicitly (``Base._compute_losses_impl(self, ...)``), e.g. SCAS skipping
#: LOUPE. It counts only when the named class's own module reaches the objective.
_EXPLICIT_CALL = re.compile(r"\b([A-Z]\w*)\._compute_losses_impl\(")


@functools.cache
def _strategy_module_sources() -> dict[str, str]:
    """Module source per class defined in the strategies package (first definition wins)."""
    import spectramr.infrastructure.training.strategies as pkg

    out: dict[str, str] = {}
    for path in sorted(pathlib.Path(next(iter(pkg.__path__))).rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r"^class (\w+)\(", text, re.M):
            out.setdefault(match.group(1), text)
    return out


def _explicit_delegate_reaches(src: str, seen: frozenset[str]) -> bool:
    """True when ``src`` calls ``Name._compute_losses_impl(`` and ``Name``'s module reaches."""
    for name in _EXPLICIT_CALL.findall(src):
        base_src = _strategy_module_sources().get(name)
        if name not in seen and base_src is not None and _reaches(base_src, seen | {name}):
            return True
    return False


def _cls(mode: str) -> type:
    path = TrainingStrategyFactory.STRATEGY_CLASS_PATHS[mode]
    module, name = path.rsplit(".", 1)
    return getattr(__import__(module, fromlist=[name]), name)


@pytest.mark.parametrize("mode", COHORT_MODES)
def test_every_cohort_strategy_declares_its_ownership(mode: str) -> None:
    cls = _cls(mode)
    assert declared_inline_losses(cls) is not None, f"{cls.__name__} declares no inline_losses"
    assert declared_folds_image_losses(cls) is not None, f"{cls.__name__} declares no folds flag"


@pytest.mark.parametrize("mode", COHORT_MODES)
def test_the_folds_flag_agrees_with_the_source(mode: str) -> None:
    """Planted-violation shape: flip any strategy's flag and this goes red."""
    cls = _cls(mode)
    if issubclass(cls, InlineObjectiveMixin):
        return  # no fold call to find: test_an_inline_engine_folds_what_the_legacy_list_says
    src = inspect.getsource(inspect.getmodule(cls))
    if "_compute_losses_impl" not in cls.__dict__ and "fold_builder_image_losses(" not in src:
        # Inherits the parent's loss hook (ulf_map via PnPStrategy): the nearest
        # declaration is the parent's, and the parent's module decides.
        parent = next(k for k in cls.__mro__[1:] if "_compute_losses_impl" in k.__dict__)
        src = inspect.getsource(inspect.getmodule(parent))
    reaches = _reaches(src)
    assert declared_folds_image_losses(cls) is reaches, (
        f"{cls.__name__}.folds_image_losses={declared_folds_image_losses(cls)} but its "
        f"_compute_losses_impl {'calls' if reaches else 'never calls'} the parent or the fold"
    )


def _inline_modes() -> list[str]:
    paths = TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    return sorted(mode for mode in paths if issubclass(_cls(mode), InlineObjectiveMixin))


INLINE_MODES = _inline_modes()


def _overrides(cls: type, part: str) -> bool:
    return getattr(cls, part) is not getattr(InlineObjectiveMixin, part)


#: Inline strategies whose declared losses go through the image fold, not a loss computer.
FOLD_MODES = [mode for mode in INLINE_MODES if not _overrides(_cls(mode), "_step_computer")]
#: Inline strategies that read named batch fields; the others take the prepared tensors.
BATCH_MODES = [
    mode for mode in INLINE_MODES if "mapping_batch(" in inspect.getsource(_cls(mode)._step_inputs)
]


def test_the_inline_modes_are_found() -> None:
    assert {"koopman_field", "ulf_dps", "acq_hypernetwork", "dispersion_bloch_ae"} <= set(
        INLINE_MODES
    )
    assert {"koopman_field", "ulf_dps"} <= set(BATCH_MODES) & set(FOLD_MODES)


#: Strategies that trained on a fixed loss of their own when the legacy list was frozen.
FOLDS_SINCE = {
    "beltrami_motion_correction",
    "cross_scanner_mrf_harmonisation",
    "field_cold_diffusion",
    "meta_learning",
}


@pytest.mark.parametrize("mode", FOLD_MODES)
def test_an_inline_engine_folds_what_the_legacy_list_says(mode: str) -> None:
    """The flag drives the engine, so the expectation comes from the hand-kept list."""
    engine = inline_strategy(_cls(mode), None, losses={"lpips": object()})._step_engine()
    assert bool(engine._declared) is (mode in FOLDING_STRATEGIES | FOLDS_SINCE)


@pytest.mark.parametrize("mode", BATCH_MODES)
def test_an_inline_strategy_rejects_a_bare_tensor_batch(mode: str) -> None:
    x = torch.zeros(1, 1, 8, 8)
    step = TrainingStepInput(input_batch=x, target_batch=x, epoch=0, iteration=0)
    with pytest.raises(ValueError, match="mapping batch"):
        inline_strategy(_cls(mode), None)._step_inputs(step)


_L1_SPELLINGS = ("l1_loss(", "F.l1", ".abs().mean()", 'shared_loss("l1")', 'graded_loss("l1")')


def _computes_l1(source: str) -> bool:
    return any(spelling in source for spelling in _L1_SPELLINGS)


@pytest.mark.parametrize(
    "planted",
    ["F.l1_loss(a, b)", "(a - b).abs().mean()", 'shared_loss("l1")(a, b)', 'graded_loss("l1")'],
)
def test_the_inline_l1_scan_sees_each_planted_spelling(planted: str) -> None:
    assert _computes_l1(planted)
    assert not _computes_l1('shared_loss("l2")(a, b)')


@pytest.mark.parametrize("mode", COHORT_MODES)
def test_an_inline_l1_declaration_matches_an_inline_l1_computation(mode: str) -> None:
    """``l1`` is inline iff the strategy's module computes an L1 itself."""
    cls = _cls(mode)
    module_src = inspect.getsource(inspect.getmodule(cls))
    computes_l1 = _computes_l1(module_src) or (
        getattr(cls, "_own_terms", None) is InlineObjectiveMixin._own_terms  # the default L1
    )
    declared = declared_inline_losses(cls)
    assert declared is not None
    if cls.__name__ == "PnPStrategy" or mode == "ulf_map":
        return  # the parent path computes every declared entry; nothing is inline
    if mode in ("field_bridge", "field_cold_diffusion"):
        # Each computes an L1 that is its own objective (endpoint anchor, restore
        # term), not an image_losses entry, so ``l1`` is NOT declared inline.
        assert "l1" not in declared
        return
    assert ("l1" in declared) is computes_l1, (cls.__name__, sorted(declared), computes_l1)


@pytest.mark.parametrize("mode", L1_TABLE_READERS)
def test_the_inline_l1_weight_is_read_from_the_table_not_a_training_block(mode: str) -> None:
    """One owner: no reader of ``training.<mode>.lambda_l1`` survives."""
    cls = _cls(mode)
    module_src = inspect.getsource(inspect.getmodule(cls))
    assert 'getattr(cfg, "lambda_l1"' not in module_src and '_g("lambda_l1"' not in module_src
    assert "_declared_inline_l1_weight()" in module_src


def test_the_weight_read_raises_without_an_l1_entry() -> None:
    cls = _cls("brenier_synthesis")
    s = cls.__new__(cls)
    s.loop_state = LoopState()
    s.config = SimpleNamespace(
        losses=SimpleNamespace(image_losses=[], kspace_losses=[], complex_losses=[])
    )
    with pytest.raises(ValueError, match=r"losses\.image_losses"):
        s._declared_inline_l1_weight()


def test_the_retired_training_block_weights_raise_at_load() -> None:
    """The 15 mode schemas lost ``lambda_l1`` (``lambda_recon`` on the VIB); a rename record
    names the owner instead of pydantic's bare 'extra forbidden'."""
    from spectramr.config.schemas.renames import RENAMES

    retired = {k for k in RENAMES if k.endswith(".lambda_l1") or k.endswith(".lambda_recon")}
    assert len(retired) == 15 and all(RENAMES[k].posture == "raise" for k in retired)
    assert "training.brenier_synthesis.lambda_l1" in retired
    assert "training.recoverability_vib.lambda_recon" in retired


# --------------------------------------------------------------------------
# The computer / env-losses route (issue #1918).
#
# ``DiffusionTrainingStrategy`` hands ``env.losses`` to
# ``UnifiedDiffusionLossComputer`` as ``losses_dict`` (route 4);
# ``XDiffusionTrainingStrategy`` iterates ``env.losses`` itself and accumulates
# ``weight * loss_val`` off the same loss-weight SSOT (route 5). Both therefore
# fold every declared entry, and both must say so -- 58 kspace_filling arms
# depend on that declaration to be verifiable at all.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", COMPUTER_ROUTE_MODES)
def test_every_computer_route_strategy_declares_its_ownership(mode: str) -> None:
    cls = _cls(mode)
    assert declared_inline_losses(cls) is not None, f"{cls.__name__} declares no inline_losses"
    assert declared_folds_image_losses(cls) is not None, f"{cls.__name__} declares no folds flag"


#: The computer's own slots, stacked with no list entry and listed by no arm.
COMPUTER_ROUTE_STRUCTURAL = {
    "diffusion": frozenset({"diffusion", "reconstruction"}),
    "x_diffusion": frozenset(),
}


@pytest.mark.parametrize("mode", COMPUTER_ROUTE_MODES)
def test_the_computer_route_strategies_claim_only_their_structural_terms(mode: str) -> None:
    """Neither computes a declared list loss itself: the computer's fidelity slot
    stands down when the same term arrives via ``losses_dict``
    (``_recon_fallback_name``), and XDiffusion's ``mse`` fallback fires only when
    ``env.losses`` is empty and is never stacked. A list loss name in
    ``inline_losses`` would make the witness EXCLUDE it from the reachability check
    it is the whole point of; the structural slot names are owned, not folded."""
    assert declared_inline_losses(_cls(mode)) == COMPUTER_ROUTE_STRUCTURAL[mode]


# --- planted violations: the pin must go red on a lying flag, both directions ---
#
# Committed rather than run once by hand (non-negotiable 15). Each feeds
# ``_reaches`` a synthetic module source, because a dynamically-built class has
# no ``inspect.getsource``. The third case is the anti-vacuity control: without
# it, a ``_reaches`` that returned False unconditionally would pass both
# violation cases and the detector would be blind.

_NO_ROUTE_SRC = """
class Lying:
    folds_image_losses = True

    def _compute_losses_impl(self, pred, target, **kw):
        return {"loss": (pred - target).abs().mean()}
"""


@pytest.mark.parametrize(
    ("declared", "src", "should_agree"),
    [
        # PLANTED: claims to fold, source shows no route at all -> pin red.
        (True, _NO_ROUTE_SRC, False),
        # PLANTED: claims to fold nothing, but forwards to the computer -> pin red.
        (False, "        losses_dict=losses_dict if losses_dict else None,", False),
        # PLANTED: claims to fold nothing, but iterates env.losses -> pin red.
        (False, "            for loss_name, loss_fn in env_losses.items():", False),
        # CONTROL: a truthful route-4 declaration -> pin green.
        (True, "        losses_dict=losses_dict if losses_dict else None,", True),
        # CONTROL: a truthful route-5 declaration -> pin green.
        (True, "            for loss_name, loss_fn in env_losses.items():", True),
        # CONTROL: a truthful "folds nothing" declaration -> pin green.
        (False, _NO_ROUTE_SRC, True),
        # CONTROL: explicit delegation to the folding base, past an intermediate -> green.
        (True, "        base = ReconstructionTrainingStrategy._compute_losses_impl(self, x)", True),
        # PLANTED: claims to fold nothing, but delegates to the folding base -> pin red.
        (False, "        base = ReconstructionTrainingStrategy._compute_losses_impl(self, x)", False),
        # CONTROL: explicit call to a base that itself delegates to the folding parent -> green.
        (True, "        base = AdversarialRobustnessStrategy._compute_losses_impl(self, x)", True),
        # PLANTED: claims to fold, explicitly calls a base whose module shows no route -> red.
        (True, "        base = AmbientDiffusionStrategy._compute_losses_impl(self, x)", False),
        # PLANTED: claims to fold, explicitly calls a class the package does not define -> red.
        (True, "        base = NoSuchStrategy._compute_losses_impl(self, x)", False),
        # PLANTED: claims to fold, hands off to a computer that DROPS the dict
        # -> pin red. This is the row the naive marker widening would have lost.
        (
            True,
            "        self.c = UnifiedDisentangledLossComputer(...)\n        losses_dict=env_losses,",
            False,
        ),
        # CONTROL: the same hand-off to a computer that reads it -> pin green.
        (
            True,
            "        self.c = UnifiedReconstructionLossComputer(...)\n        losses_dict=env_losses,",
            True,
        ),
    ],
)
def test_the_pin_distinguishes_a_truthful_flag_from_a_lying_one(
    declared: bool, src: str, should_agree: bool
) -> None:
    assert (declared is _reaches(src)) is should_agree


def test_every_route_marker_is_load_bearing() -> None:
    """Each marker names a route some real strategy actually takes.

    A marker nothing exercises is dead vocabulary that makes the pin look wider
    than it is (the ``dedup-gate-enumerates-only-known-owners`` shape). Scanned
    over the whole strategies package, not the parametrized modes: the 30 modes
    above happen to use routes 2-5 only, so a mode-scoped version of this check
    reported route 1 as dead while 37 call sites use it.
    """
    import pathlib

    import spectramr.infrastructure.training.strategies as pkg

    root = pathlib.Path(next(iter(pkg.__path__)))
    blob = "\n".join(
        f.read_text(encoding="utf-8", errors="replace") for f in sorted(root.rglob("*.py"))
    )
    assert blob, "strategies package read as empty -- the scan, not the markers, is broken"
    unused = [m for m in ROUTE_MARKERS if m not in blob]
    assert not unused, f"ROUTE_MARKERS entries no strategy uses: {unused}"


# --------------------------------------------------------------------------
# The wide gate (issue #1918).
#
# The two pins above read 30 of the 153 strategy classes. The other 123 were
# never asked whether their flag is true, and a strategy that INHERITS
# ``folds_image_losses = True`` from a base while overriding the hook with a
# body that folds nothing is a silent PASS in the witness -- the exact shape
# that left 58 kspace_filling arms unverifiable.
# --------------------------------------------------------------------------

STRATEGY_PATHS = tuple(sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())))


def _cls_from_path(path: str) -> type:
    module, name = path.rsplit(".", 1)
    return getattr(__import__(module, fromlist=[name]), name)


def _hook_owner(cls: type) -> type | None:
    """The class whose ``_compute_losses_impl`` actually runs for ``cls``.

    Not ``cls`` itself: a strategy may inherit the hook from a mixin or a base,
    and it is the RUNNING body that decides whether the builder's losses reach
    the objective -- so the scan follows the MRO to the definer, whoever
    declared the flag.
    """
    return next((k for k in cls.__mro__ if "_compute_losses_impl" in k.__dict__), None)


def _class_source(cls: type) -> str:
    """``inspect.getsource(cls)`` with the duplicate-definition trap closed.

    ``getsource`` finds a class by NAME in the module, so in a file that defines
    the name twice it may hand back the wrong body (memory:
    name-keyed-dict-collapses-duplicate-defs -- 8 strategy files do this). Fail
    loud rather than pin against a stub.
    """
    module_src = inspect.getsource(inspect.getmodule(cls))
    definitions = sum(
        1
        for node in ast.walk(ast.parse(module_src))
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__
    )
    assert definitions == 1, (
        f"{cls.__module__} defines {cls.__name__} {definitions} times -- inspect.getsource "
        f"cannot tell them apart, so this pin would read an arbitrary one"
    )
    source = inspect.getsource(cls)
    # A body moved to a sibling ``*_steps`` module is still part of the class's objective.
    module = inspect.getmodule(cls)
    for name, obj in vars(module).items():
        owner = getattr(obj, "__module__", "") or ""
        in_steps = owner.rsplit(".", 1)[-1].endswith(("_steps", "_step"))
        if inspect.isfunction(obj) and in_steps and name in source:
            source += "\n" + inspect.getsource(obj)
    # A loss hook bound in the class body from another module is the body that runs.
    hook = cls.__dict__.get("_compute_losses_impl")
    if inspect.isfunction(hook) and hook.__module__ != cls.__module__:
        source += "\n" + inspect.getsource(hook)
    return source + _split_package_sources(module)


_STRATEGIES_PKG = "spectramr.infrastructure.training.strategies"


def _split_package_sources(module: Any) -> str:
    """Sibling modules of a subpackage that ``module`` imports, transitively.

    The diffusion loss pass moved out of ``strategy.py`` into ``losses_pass`` and ``losses_terms``;
    the route to the objective lives there, and ``strategy.py`` only imports it.
    """
    import importlib

    pkg = module.__name__.rsplit(".", 1)[0]
    if pkg == _STRATEGIES_PKG:
        return ""
    pending, seen, out = [module], {module.__name__}, []
    while pending:
        current = pending.pop()
        source = inspect.getsource(current)
        found = re.findall(rf"^from ({re.escape(pkg)}\.\w+) import", source, re.M)
        for name in found:
            if name not in seen:
                seen.add(name)
                sibling = importlib.import_module(name)
                out.append(inspect.getsource(sibling))
                pending.append(sibling)
    return "\n" + "\n".join(out)


@pytest.mark.parametrize("path", STRATEGY_PATHS, ids=lambda p: p.rsplit(".", 1)[1])
def test_a_strategy_that_claims_to_fold_shows_a_route(path: str) -> None:
    """Every class whose EFFECTIVE ``folds_image_losses`` is True must show a route.

    One-directional on purpose -- ``declared is True`` implies a route, but a
    False declaration is not required to show none. The asymmetry is in the
    consequences: declaring False makes the witness report every non-inline
    ``image_losses`` entry through ``unreachable_image_losses``, so
    under-declaring is loud and self-punishing, while over-declaring buys a
    silent PASS. Only the silent direction needs a gate. (It is also what lets
    ``SSDUReconstructionStrategy`` declare False truthfully: it matches route 5
    textually, but its loop body is ``if "ssdu" in name`` -- every other
    declared image loss is skipped, and no textual marker can see that filter.)

    Scanned at CLASS granularity, not the module: strategy files hold several
    classes, so a module scan lets one sibling's fold clear a neighbour that
    folds nothing. Not the method body either -- ``ReconstructionTrainingStrategy``
    keeps its fold in ``_apply_builder_image_losses``, a separate method of the
    same class, and a method-scoped scan falsely accuses it.
    """
    cls = _cls_from_path(path)
    if declared_folds_image_losses(cls) is not True:
        pytest.skip("does not claim to fold -- the witness reports it, no silent PASS to catch")
    owner = _hook_owner(cls)
    if owner is None:
        pytest.skip("defines no _compute_losses_impl anywhere in its MRO")
    if owner is InlineObjectiveMixin:
        # The flag drives the default fold; a class with its own computer must hand it the losses.
        if _overrides(cls, "_step_computer"):
            src = inspect.getsource(cls._step_computer)
            handed = ("losses", "own_loss_computer(", "super()._step_computer(")
            assert any(route in src for route in handed)
        return
    assert _reaches(_class_source(owner)), (
        f"{cls.__name__}.folds_image_losses is True, but the _compute_losses_impl that runs "
        f"for it ({owner.__name__}) shows no route to the objective: none of {ROUTE_MARKERS} "
        f"appears in its class body (or route 4 appears but hands off to a dropping computer). "
        f"Either it folds and the route is unrecognised, or the flag is a lie and every "
        f"declared losses.image_losses entry on its arms is silently discarded."
    )


def test_every_dropping_computer_is_named() -> None:
    """``DROPPING_COMPUTERS`` is exact against the computers package.

    The one-owner half of non-negotiable 17: the constant decides whether route 4
    counts, so an unnamed third dropper would silently clear a strategy. Shrink-only
    -- a computer that LEARNS to read ``losses_dict`` must leave the set in the same
    change, and a new one that ignores it must be added here or this goes red.
    """
    import spectramr.models.losses.computers as computers_pkg

    root = pathlib.Path(next(iter(computers_pkg.__path__)))
    drops: set[str] = set()
    for file in sorted(root.rglob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or not node.name.endswith("LossComputer"):
                continue
            hooks = [
                fn
                for fn in node.body
                if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef)
                and fn.name in {"compute", "compute_forward_loss"}
            ]
            # An abstract ``compute`` declares the signature and computes nothing,
            # so it cannot drop what it never receives. Detected by the decorator,
            # not by a ``Base*`` name match: the next abstract layer may be spelled
            # anything (pitfall #15 -- a gate is only as wide as its ugliest shape).
            if any(
                isinstance(d, ast.Name) and d.id == "abstractmethod"
                for fn in hooks
                for d in fn.decorator_list
            ):
                continue
            body = "\n".join(ast.unparse(fn) for fn in hooks)
            if body and "losses_dict" not in body:
                drops.add(node.name)
    assert drops, "computers package scanned as empty -- the scan, not the set, is broken"
    assert drops == DROPPING_COMPUTERS, (
        f"DROPPING_COMPUTERS is stale: only in the set {sorted(DROPPING_COMPUTERS - drops)}, "
        f"only in the source {sorted(drops - DROPPING_COMPUTERS)}"
    )


# --------------------------------------------------------------------------
# Hand-written objectives (loss-creation-paths review 2026-11-14).
#
# These strategies override ``_compute_losses_impl`` with their own objective.
# Each now states which declared names it computes inline (at their loss-table
# weight) and whether every other declared image loss folds onto its
# (prediction, target) pair. A False declaration makes the witness reject every
# other entry, so a list entry is either trained at its weight or refused.
# --------------------------------------------------------------------------

INLINE_OBJECTIVES: dict[str, tuple[frozenset[str], bool]] = {
    "privileged_learning": (frozenset(), False),
    "bloch_manifold_dps": (frozenset({"l2"}), False),
    "trajectory_recon": (frozenset({"l2"}), False),
    "spatiotemporal_mrf_recon": (frozenset({"l1"}), True),
    "riemannian_mrf_diffusion": (frozenset({"l2"}), False),
    "adaptive_sfc_hssc": (frozenset({"l1"}), True),
    "conformal_diffusion_recon": (frozenset({"l2"}), True),
    "cortical_conformal_fmri_recon": (frozenset({"l1"}), True),
    "cortical_conformal_recon": (frozenset({"l1"}), True),
    "beltrami_epi_distortion": (frozenset({"beltrami_epi_residual"}), False),
    "teichmuller_cold_diffusion": (frozenset(), True),
    "bloch_equivariant_translation": (frozenset({"l1"}), True),
    "dtn2s": (frozenset({"l2"}), False),
    "score_field_tomography": (
        frozenset({"score_matching", "conditional_score_matching"}),
        False,
    ),
    "physics_equivariant_ssl": (frozenset({"physics_equivariance"}), False),
    "riemannian_bloch_diffusion": (frozenset({"fisher_quadratic_foreground"}), False),
    "generative": (frozenset(), False),
    "pinn": (frozenset({"data_consistency", "unit_norm_coil", "helmholtz_pde", "magnitude_tv"}), False),
    "distillation": (frozenset({"l1", "ssim", "hfen", "marker_corruption", "distill"}), True),
    "pma_varnet": (frozenset({"l1", "ssim", "marker_corruption"}), False),
    "motion_meta": (frozenset({"l1", "ssim", "hfen"}), True),
}


@pytest.mark.parametrize("mode", sorted(INLINE_OBJECTIVES))
def test_a_hand_written_objective_declares_its_ownership(mode: str) -> None:
    inline, folds = INLINE_OBJECTIVES[mode]
    cls = _cls(mode)
    assert declared_inline_losses(cls) == inline
    assert declared_folds_image_losses(cls) is folds


@pytest.mark.parametrize("mode", sorted(INLINE_OBJECTIVES))
def test_the_witness_rejects_a_decoy_only_where_nothing_folds(mode: str) -> None:
    """``hfen`` is registered and never inline here: it trains iff the strategy folds."""
    from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
        loss_ownership_defect,
    )

    inline, folds = INLINE_OBJECTIVES[mode]
    cls = _cls(mode)
    decoy = "lpips" if "hfen" in inline else "hfen"
    message, declared = loss_ownership_defect([decoy], cls)
    assert declared
    assert (message is None) is folds, message
    message, _ = loss_ownership_defect(sorted(inline), cls)
    assert message is None


class _Probe:
    """A folded image loss whose value is known: mean squared error plus 0.25."""

    def __call__(self, pred: Any, target: Any) -> Any:
        return (pred - target).pow(2).mean() + 0.25


def _env(generator: Any, losses: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(generator=generator, losses=losses)


def _fold_delta(build: Any, call: Any, weight: float = 0.3) -> tuple[float, float, float]:
    """``(total with hfen folded, total without, the probe's value)`` on one seed."""
    probe = _Probe()
    totals = []
    for losses in ({}, {"hfen": probe}):
        strategy = build(losses)
        strategy._declared_weights = {**strategy._declared_weights, "hfen": weight}
        strategy._loss_weight_table = weight_table(strategy._declared_weights)
        torch.manual_seed(0)
        out = call(strategy)
        totals.append(out)
    value = float(totals[1]["loss_hfen"])
    return float(totals[1]["g_total_loss"]), float(totals[0]["g_total_loss"]), value


def _image_strategy(cls: type, losses: dict[str, Any], **attrs: Any) -> Any:
    torch.manual_seed(1)
    s = object.__new__(cls)
    s.loop_state = LoopState()
    s.env = _env(torch.nn.Conv2d(1, 1, 1), losses)
    for key, value in attrs.items():
        setattr(s, key, value)
    if "_declared_weights" in attrs:
        s._loss_weight_table = weight_table(attrs["_declared_weights"])
    return s


def _xy() -> tuple[Any, Any]:
    g = torch.Generator().manual_seed(2)
    return torch.randn(2, 1, 8, 8, generator=g), torch.randn(2, 1, 8, 8, generator=g)


def _folding_cases() -> dict[str, tuple[Any, Any]]:
    from spectramr.infrastructure.physics.data_consistency import ConformalDataConsistency
    from spectramr.infrastructure.training.strategies import (
        beltrami_motion_cortical_strategies as bmc,
    )
    from spectramr.infrastructure.training.strategies import fmri_surface_strategies as fs
    from spectramr.infrastructure.training.strategies import mrf_kspace_strategies as mrf
    from spectramr.infrastructure.training.strategies import sfc_conformal_kspace_strategies as sfc

    x, y = _xy()
    l1 = {"_declared_weights": {"l1": 1.0}, "lambda_l1": 1.0}
    mask = {"mask": torch.ones(2, 1, 8, 8), "conformal_jacobian": torch.ones(2, 1, 8, 8)}
    # Identity resampling onto the disk: the cortical paths refuse a batch without the grid.
    eye = torch.eye(2, 3).expand(2, 2, 3)
    grid = torch.nn.functional.affine_grid(eye, (2, 1, 8, 8), align_corners=True)
    cortex = {"cortex_flatten_grid": grid}
    return {
        "spatiotemporal_mrf_recon": (
            lambda L: _image_strategy(
                mrf.SpatiotemporalMRFReconStrategy, L, lambda_mu=0.01, lambda_nu=0.01, **l1
            ),
            lambda s: s._compute_losses_impl(x, y, epoch=0),
        ),
        "adaptive_sfc_hssc": (
            lambda L: _image_strategy(sfc.AdaptiveSFCHSSCStrategy, L, sfc=None, **l1),
            lambda s: s._compute_losses_impl(x, y, epoch=0),
        ),
        "conformal_diffusion_recon": (
            lambda L: _image_strategy(
                sfc.ConformalDiffusionReconStrategy,
                L,
                sigma_min=0.01,
                sigma_max=1.0,
                dc=ConformalDataConsistency(alpha=1.0),
                _mse_weight=1.0,
                _declared_weights={"l2": 1.0},
            ),
            lambda s: s._compute_losses_impl(x, y, epoch=0, batch=mask),
        ),
        "cortical_conformal_fmri_recon": (
            lambda L: _image_strategy(
                fs.CorticalConformalFMRIReconStrategy, L, lambda_curv=0.1, **l1
            ),
            lambda s: s._compute_losses_impl(x, y, epoch=0, batch=cortex),
        ),
        "cortical_conformal_recon": (
            lambda L: _image_strategy(bmc.CorticalConformalReconStrategy, L, lambda_curv=0.1, **l1),
            lambda s: s._compute_losses_impl(x, y, epoch=0, batch=cortex),
        ),
    }


@pytest.mark.parametrize(
    "mode",
    [
        "spatiotemporal_mrf_recon",
        "adaptive_sfc_hssc",
        "conformal_diffusion_recon",
        "cortical_conformal_fmri_recon",
        "cortical_conformal_recon",
    ],
)
def test_a_declared_image_loss_adds_weight_times_its_value(mode: str) -> None:
    build, call = _folding_cases()[mode]
    with_fold, without, value = _fold_delta(build, call)
    assert with_fold - without == pytest.approx(0.3 * value, rel=1e-5)


@pytest.mark.parametrize("weight", [1.0, 2.5])
def test_the_inline_term_trains_at_its_declared_weight(weight: float) -> None:
    """Unweighted before this change; the arms now declare 1.0, so their objective is unchanged."""
    from spectramr.infrastructure.training.strategies import mrf_kspace_strategies as mrf

    x, y = _xy()
    s = _image_strategy(
        mrf.SpatiotemporalMRFReconStrategy,
        {},
        lambda_mu=0.0,
        lambda_nu=0.0,
        lambda_l1=weight,
        _declared_weights={"l1": weight},
    )
    out = s._compute_losses_impl(x, y, epoch=0)
    recon = s.env.generator(x)
    assert float(out["g_total_loss"]) == pytest.approx(weight * float((recon - y).abs().mean()))


def test_the_dsm_mse_is_scaled_by_its_declared_weight() -> None:
    from spectramr.infrastructure.training.strategies import mrf_kspace_strategies as mrf

    class _Score(torch.nn.Module):
        def forward(self, theta: Any, sigma: Any, fingerprint: Any) -> Any:
            return theta * 0.5

    target = torch.rand(3, 5)
    totals = []
    for weight in (1.0, 3.0):
        s = object.__new__(mrf.RiemannianMRFDiffusionStrategy)
        s.loop_state = LoopState()
        s.env = _env(_Score(), {})
        s.sigma_min, s.sigma_max = 0.01, 1.0
        s._loss_weight_table = weight_table({"l2": weight})
        s._declare_model_input = lambda *a, **k: None
        torch.manual_seed(0)
        out = s._compute_losses_impl(None, target, epoch=0, fingerprint=torch.zeros(3, 4))
        totals.append((float(out["g_total_loss"]), float(out["riemannian_mrf_dsm"])))
    assert totals[0][0] == pytest.approx(totals[0][1])
    assert totals[1][0] == pytest.approx(3.0 * totals[1][1])


def test_an_undeclared_inline_weight_raises() -> None:
    from spectramr.infrastructure.training.strategies.mrf_kspace_strategies import _inline_weight

    with pytest.raises(ValueError, match=r"name: mse"):
        _inline_weight({"l1": 1.0}, "l2", "mse", "RiemannianMRFDiffusionStrategy")


# Each edited arm, the weights its strategy now reads from the table, and the
# weights that ran before (the training-block weights are unchanged and not listed).
ARM_WEIGHTS: dict[str, dict[str, float]] = {
    "sfc_conformal_2026/idea_1_adaptive_sfc_hssc.yaml": {"l1": 1.0},
    "sfc_conformal_2026/idea_1_fixed_hilbert_control.yaml": {"l1": 1.0},
    "novel_2026/idea_3_bloch_eq_03T_to_15T.yaml": {"l1": 1.0},
    "vf/exp_p2_b2_bloch_manifold_dps.yaml": {"l2": 1.0},
    "vf/eval_c2_m4raw_motion_subset.yaml": {"l1": 10.0, "marker_corruption": 2.0, "distill": 1.0},
    "vf/eval_c3_phantom_validation.yaml": {"l1": 10.0, "marker_corruption": 2.0, "distill": 1.0},
    "vf/eval_c7_multi_reader.yaml": {"l1": 10.0, "marker_corruption": 2.0, "distill": 1.0},
    "vf/exp_c4_hallucination_primary.yaml": {
        "l1": 10.0, "ssim": 0.0, "hfen": 0.0, "marker_corruption": 2.0, "distill": 1.0
    },
    "vf/experiment_vf_method_c_distillation_v2.yaml": {
        "l1": 10.0, "ssim": 0.0, "hfen": 0.0, "marker_corruption": 2.0, "distill": 1.0
    },
    "physics_driven/experiment_pinn_csm_estimation.yaml": {
        "helmholtz_pde": 0.1, "magnitude_tv": 0.001, "data_consistency": 1.0, "unit_norm_coil": 10.0
    },
    "sfc_conformal_2026/idea_2_conformal_diffusion_recon.yaml": {"l2": 1.0},
    "fmri_2026/ablations/idea_3_no_curvature_regularisation.yaml": {"l1": 1.0},
    "fmri_2026/idea_3_cortical_conformal_fmri.yaml": {"l1": 1.0},
    "sfc_conformal_2026/idea_5_cortical_conformal_recon.yaml": {"l1": 1.0},
    "normalizing_flows/equivariant_flow_so2.yaml": {},
    "normalizing_flows/glow_brain.yaml": {},
    "privileged/exp_privileged_learning.yaml": {},
    "privileged/exp_privileged_learning_no_domain_adv.yaml": {},
    "privileged/exp_privileged_learning_no_privilege.yaml": {},
    "privileged/exp_privileged_learning_teacher.yaml": {},
    "spec_tasks/task_method_iii_privileged.yaml": {},
    "novel_2026/idea_5_riemannian_qmap_brain.yaml": {"fisher_quadratic_foreground": 1.0},
    "mrf_2026/ablations/idea_2_extra_wide_diffusion.yaml": {"l2": 1.0},
    "mrf_2026/ablations/idea_2_high_sigma_diffusion.yaml": {"l2": 1.0},
    "mrf_2026/idea_2_riemannian_mrf_diffusion.yaml": {"l2": 1.0},
    "novel_2026/idea_2_score_field_tomography.yaml": {
        "score_matching": 1.0,
        "conditional_score_matching": 1.0,
    },
    "mrf_2026/ablations/idea_1_linear_rotation_schedule.yaml": {"l1": 1.0},
    "mrf_2026/idea_1_spatiotemporal_mrf_recon.yaml": {"l1": 1.0},
    "sfc_conformal_2026/idea_6_teichmuller_cold_diffusion.yaml": {},
    "trajectory_recon/exp_vf_35_spiral_baseline_v2.yaml": {"l2": 1.0},
    "trajectory_recon/exp_vf_35_spiral_v2.yaml": {"l2": 1.0},
    "fmri_2026/idea_2_beltrami_epi_distortion.yaml": {"beltrami_epi_residual": 1.0},
    "pma/experiment_pma_01_baseline.yaml": {"l1": 10.0, "ssim": 0.0, "marker_corruption": 2.0},
}


@pytest.mark.parametrize("arm", sorted(ARM_WEIGHTS))
def test_an_edited_arm_trains_what_it_trained_before_and_passes_the_witness(arm: str) -> None:
    """The weights an arm's strategy reads now equal the ones that ran, and no entry is refused."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
    from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
        declared_image_loss_names,
        loss_ownership_defect,
    )

    root = pathlib.Path(__file__).resolve().parents[5] / "experiments" / "inprogress"
    settings = TrainingSettings.from_yaml(str(root / arm))
    cls = TrainingStrategyFactory().get_strategy_class(settings)
    inline = declared_inline_losses(cls) or frozenset()
    declared = declared_loss_weights(settings)
    expected = ARM_WEIGHTS[arm]
    assert {k: declared.get(k, 0.0) for k in inline | expected.keys()} == {
        k: expected.get(k, 0.0) for k in inline | expected.keys()
    }
    message, _ = loss_ownership_defect(declared_image_loss_names(settings), cls)
    assert message is None, message


def _bloch_eq_strategy(losses: dict[str, Any]) -> Any:
    from spectramr.infrastructure.training.strategies.bloch_equivariant_translation_strategy import (
        BlochEquivariantTranslationStrategy,
    )
    from spectramr.models.losses.registry import create_loss

    g = torch.Generator().manual_seed(3)
    sim = (torch.rand(1, 1, 8, 8, generator=g), torch.rand(1, 1, 8, 8, generator=g))
    return _image_strategy(
        BlochEquivariantTranslationStrategy,
        losses,
        lambda_l1=1.0,
        lambda_eq=1.0,
        lambda_cycle=0.0,
        unpaired_patch=8,
        bloch_eq_loss=create_loss("bloch_equivariance_residual"),
        _simulate_pair=lambda n: sim,
        _declared_weights={"l1": 1.0},
    )


def test_bloch_equivariant_translation_folds_a_declared_loss() -> None:
    x, y = _xy()
    with_fold, without, value = _fold_delta(
        _bloch_eq_strategy, lambda s: s._compute_losses_impl(x, y, epoch=0)
    )
    assert with_fold - without == pytest.approx(0.3 * value, rel=1e-5)


def test_a_zero_weight_cycle_is_logged_without_a_backward() -> None:
    x, y = _xy()
    strategy = _bloch_eq_strategy({})
    grad: list[bool] = []
    strategy.generator_model.register_forward_hook(lambda _m, _i, out: grad.append(out.requires_grad))
    logged = []
    for weight in (0.0, 0.1):
        strategy.lambda_cycle = weight
        logged.append(strategy._compute_losses_impl(x, y, epoch=0)["bloch_eq_cycle"])
    assert grad == [True, True, False, True, True, True]
    assert torch.equal(logged[0], logged[1])


def test_the_registered_bloch_residual_is_the_inline_mse() -> None:
    """Rule: an inline duplicate that agrees numerically is replaced by the registered loss."""
    from spectramr.models.losses.registry import create_loss

    a, b = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
    registered = create_loss("bloch_equivariance_residual")(a, b)["bloch_equivariance_residual"]
    assert float(registered) == pytest.approx(float(torch.nn.functional.mse_loss(a, b)))
    equivariance = create_loss("physics_equivariance")(a, b)["physics_equivariance"]
    assert float(equivariance) == pytest.approx(float(torch.nn.functional.mse_loss(a, b)))


def test_the_registered_teichmuller_geodesic_is_not_the_inline_regulariser() -> None:
    """The inline term penalises second differences of log K; the registered one, first
    differences. They disagree, so the strategy keeps its own and refuses the list entry."""
    from spectramr.models.losses.registry import create_loss

    r = torch.linspace(0.1, 0.8, 8) ** 2
    log_k = ((1.0 + r) / (1.0 - r)).log()
    inline = float(log_k.diff().diff().pow(2).mean())
    registered = float(
        create_loss("teichmuller_geodesic")(r, r, r_schedule=r)["teichmuller_geodesic"]
    )
    assert registered != pytest.approx(inline)


def test_distillation_folds_a_declared_loss_onto_the_student_pair() -> None:
    from spectramr.infrastructure.training.strategies.distillation_strategy import (
        ConcreteDistillationStrategy,
    )

    class _Twin:
        marker_mask = torch.ones(1, 1, 8, 8)

        def __call__(self, image: Any) -> Any:
            return image * 0.9, image * 0.1, None

    def build(losses: dict[str, Any]) -> Any:
        s = _image_strategy(
            ConcreteDistillationStrategy,
            losses,
            device=torch.device("cpu"),
            simulator=_Twin(),
            _teacher=None,
            loss_l1=lambda p, t: (p - t).abs().mean(),
            loss_ssim=lambda p, t: p.mean() * 0,
            loss_hfen=lambda p, t: p.mean() * 0,
            loss_marker=lambda p, t, **k: (p - t).pow(2).mean(),
            _lambda_l1=10.0,
            _lambda_ssim=0.0,
            _lambda_hfen=0.3,  # agrees with the hfen _fold_delta declares in losses.*
            _lambda_marker=2.0,
            _lambda_distill=1.0,
            _declared_weights={"l1": 10.0, "marker_corruption": 2.0, "distill": 1.0},
        )
        s.env.generator = torch.nn.Conv2d(2, 2, 1).eval()
        s._ensure_image_domain_target = lambda t: t
        return s

    target = torch.randn(2, 2, 8, 8)
    with_fold, without, value = _fold_delta(
        build, lambda s: s._compute_losses_impl(None, target, epoch=0)
    )
    assert with_fold - without == pytest.approx(0.3 * value, rel=1e-5)


def test_distillation_reads_its_weights_from_the_table_not_schema_defaults() -> None:
    """An arm declaring l1 at 3 trains l1 at 3; undeclared ssim/hfen/marker/distill are off."""
    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.strategies import distillation_strategy as mod

    s = object.__new__(mod.ConcreteDistillationStrategy)
    s.loop_state = LoopState()
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"}, image_losses=[{"name": "l1", "weight": 3.0}]
        )
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "build_simulator_from_config", lambda config, device: None)
        mp.setattr(
            mod, "build_listed_losses", lambda losses, names, device: {n: torch.nn.Identity() for n in names}
        )
        mp.setattr(mod.ConcreteDistillationStrategy, "_load_teacher", lambda self: None)
        mp.setattr(
            mod.ConcreteDistillationStrategy, "_resolve_validation_input", staticmethod(lambda c: "x")
        )
        s._setup_strategy_specific_components()
    assert (s._lambda_l1, s._lambda_ssim, s._lambda_hfen) == (3.0, 0.0, 0.0)
    assert (s._lambda_marker, s._lambda_distill) == (0.0, 0.0)


def test_the_generative_strategy_raises_instead_of_training_an_mse() -> None:
    from spectramr.infrastructure.training.strategies.generative import GenerativeTrainingStrategy

    s = object.__new__(GenerativeTrainingStrategy)
    s.loop_state = LoopState()
    s.config = None
    with pytest.raises(TypeError, match="likelihood"):
        s._compute_losses_impl(None, torch.randn(2, 1, 4, 4), epoch=0, model=torch.nn.Identity())


# ── an inline l1 obeys its declared warm-up: the one resolver ─────────────────────

_WINDOW = 100

#: (mode, the component holding the unweighted l1 value) for the type-B harness above.
_INLINE_L1_MODES = (
    ("spatiotemporal_mrf_recon", "stmrf_param_fidelity"),
    ("adaptive_sfc_hssc", "adaptive_sfc_recon"),
    ("cortical_conformal_fmri_recon", "cortical_fmri_recon"),
    ("cortical_conformal_recon", "cortical_recon"),
)


def _at(strategy: Any, iteration: int) -> Any:
    strategy._loss_weight_table = weight_table({"l1": 2.0}, window=_WINDOW, gated=["l1"])
    strategy.loop_state = SimpleNamespace(iteration=iteration, loss_weight_overrides={})
    return strategy


@pytest.mark.parametrize(("mode", "key"), _INLINE_L1_MODES)
def test_the_inline_l1_is_held_inside_the_warmup_window(mode: str, key: str) -> None:
    """Red before the inline readers used resolve_loss_weight: the term ran at 2.0 from step 0."""
    build, call = _folding_cases()[mode]
    totals = {}
    for iteration in (0, _WINDOW):
        torch.manual_seed(0)
        out = call(_at(build({}), iteration))
        totals[iteration] = (float(out["g_total_loss"]), float(out[key]))
    (held, value), (live, _) = totals[0], totals[_WINDOW]
    assert live - held == pytest.approx(2.0 * value, rel=1e-5)


def test_a_field_strategy_inline_l1_is_held_inside_the_warmup_window() -> None:
    from spectramr.infrastructure.training.strategies.bloch_field_strategy import (
        BlochFieldStrategy,
    )

    class _Gen(torch.nn.Module):
        def forward(self, x: Any, field_strength: Any = None) -> Any:
            return x * 0.5

    x, y = _xy()
    batch = {"input": x, "target": y, "field_strength_target": torch.ones(2)}
    totals = []
    for iteration in (0, _WINDOW):
        s = _at(_image_strategy(BlochFieldStrategy, {}), iteration)
        s.env.generator = _Gen()
        totals.append(float(inline_step(s, batch)["g_total_loss"]))
    assert totals[0] == 0.0
    assert totals[1] == pytest.approx(2.0 * float((x * 0.5 - y).abs().mean()))


#: The strategies that read an inline l1 weight off the table at construction.
_INLINE_L1_READERS = re.compile(
    r"(self\.(?:_?lambda_l1|_\w+_lambda_l1|_vib_lambda_recon)\s*\*)"
    r"|(getattr\(self, \"_\w+_lambda_(?:l1|recon)\", 1\.0\))"
)


def _inline_l1_static_uses(text: str) -> list[str]:
    return [m.group(0) for m in _INLINE_L1_READERS.finditer(text)]


def test_no_strategy_applies_a_static_inline_l1_weight() -> None:
    """Every inline l1 is weighted by ``_live_loss_weight`` at its use, never a cached number."""
    root = pathlib.Path(__file__).resolve().parents[5] / "src/spectramr/infrastructure/training"
    found = {
        p.name: uses
        for p in sorted((root / "strategies").glob("*.py"))
        if (uses := _inline_l1_static_uses(p.read_text()))
    }
    assert not found, found


@pytest.mark.parametrize(
    "planted",
    [
        "total = self.lambda_l1 * recon_loss",
        "g = self._lambda_l1 * loss_l1",
        'lambda_l1=getattr(self, "_fno_lambda_l1", 1.0)',
        "x = self._vib_lambda_recon * r",
    ],
)
def test_the_static_use_scan_sees_each_planted_shape(planted: str) -> None:
    assert _inline_l1_static_uses(planted)

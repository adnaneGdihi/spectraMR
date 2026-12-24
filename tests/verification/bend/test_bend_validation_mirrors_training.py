"""Validation prepares the model input as training does, as the proven Bend model decides.

One law set (``verification/bend/execute/validation_mirrors_training``) proves the
``prepares_model_input`` gate in ``BaseTrainingStrategy.train_step``,
``validation_prepared_input`` and the ``KspaceMixin._prepare_model_input`` both run. Here
every class in the live strategy table goes through the real training and validation
paths on every stated config, and the outcome is compared with the model's.
"""

from __future__ import annotations

import inspect
import itertools
import json
import shutil
from pathlib import Path

import pytest
import validation_mirror_harness as h
from bend_toolchain import BEND_ROOT
from validation_mirror_mutants import MUTANTS

from spectramr.infrastructure.builders.leaf.adapter_builders import declared_chain_domain
from spectramr.infrastructure.training.strategies import base
from spectramr.infrastructure.training.strategies.mixins import metrics_mixin as mm
from tests.unit.infrastructure.training.strategies._diffusion_source import method_source

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "execute" / "validation_mirrors_training"
CONFIGS = list(itertools.product(h.SHAPES, h.INPUT_TYPES, h.MODEL_DOMAINS, h.BRIDGES))
#: The classes whose own ``_prepare_model_input`` runs before the conversion at training.
CONVERSION_OVERRIDES = {"IBActiveAcquisitionStrategy"}


@pytest.fixture(scope="module")
def classes() -> list[type]:
    return h.strategy_classes()


@pytest.fixture(scope="module")
def python_side(classes) -> list[tuple[tuple, str]]:
    """(facts, observed outcome) for every class, phase and config."""
    return [
        (h.facts(cls, phase, cfg), h.observe(cls, phase, cfg))
        for cls in classes
        for phase in h.PHASES
        for cfg in CONFIGS
        if h.in_scope(cls, phase, cfg)
    ]


def _bend_outcomes(rows: list[tuple], run_bend, work: Path) -> dict[tuple, str]:
    shutil.copy(LAW_DIR / "model.bend", work / "model.bend")
    (work / "cases.bend").write_text(h.bend_cases(rows))
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    codes = json.loads(proc.stdout.strip().splitlines()[-1])
    return {row: h.OUTCOMES[c] for row, c in zip(rows, codes, strict=True)}


#: Stand-ins carrying each declaration: the model's facts read nothing else off a class.
class _On:
    prepares_model_input = True


class _Off:
    prepares_model_input = False


_DECLARED = (_On, _Off)


@pytest.fixture(scope="module")
def bend_side(run_bend, tmp_path_factory) -> dict[tuple, str]:
    """The model's outcome on every fact row the stated configs can produce."""
    rows = sorted(
        {h.facts(cls, phase, cfg) for cls in _DECLARED for phase in h.PHASES for cfg in CONFIGS}
    )
    return _bend_outcomes(rows, run_bend, tmp_path_factory.mktemp("validation_mirror"))


def test_python_matches_the_proven_model(python_side, bend_side) -> None:
    bad = [(f, p, bend_side[f]) for f, p in python_side if p != bend_side[f]]
    assert not bad, f"{len(bad)} of {len(python_side)} disagree: {bad[:5]}"


def test_cases_cover_every_route(classes, python_side) -> None:
    seen = {(f[1], p) for f, p in python_side}
    assert seen == {(ph, o) for ph in h.PHASES for o in h.OUTCOMES}, seen
    assert {bool(c.prepares_model_input) for c in classes} == {True, False}
    assert len(classes) >= 150
    prepared = {f for f, p in python_side if f[0]}
    for i, values in ((2, {"Mapping", "Complex", "Stacked", "Plain"}), (4, set(h.MODEL_DOMAINS.values())),
                      (3, {True, False}), (5, {True, False})):  # fmt: skip
        assert {f[i] for f in prepared} == values


def test_the_stated_bridge_is_the_declared_chain_domain() -> None:
    """Each case's bridge fact is what the production chain reader says of its config."""
    for name, (_, says) in h.BRIDGES.items():
        cfg = h.config(("one_channel", None, None, name))
        assert (declared_chain_domain(cfg.adapters, "pre_model") == "kspace") is says, name


def test_only_the_named_classes_prepare_before_the_conversion(classes) -> None:
    """An override runs only at training; it must end in the conversion the model covers."""
    over = {c for c in classes if c._prepare_model_input is not h.REAL_PREPARE}
    assert {c.__name__ for c in over} == CONVERSION_OVERRIDES
    for cls in over:
        assert "super()._prepare_model_input(" in inspect.getsource(cls._prepare_model_input)


def test_an_unprepared_mapping_does_not_reach_the_training_forward(classes) -> None:
    """The one case outside the law set: it raises rather than feeding the model."""
    off = next(c for c in classes if not c.prepares_model_input)
    with pytest.raises(AttributeError, match="shape"):
        h.observe(off, "Train", ("mapping", None, None, "none"))


def _own_train_step_prepares(cls) -> bool | None:
    """Whether a class's OWN train_step runs the preparation; None when it defers to the base gate."""
    owner = next(k for k in cls.__mro__ if "train_step" in vars(k))
    if owner is base.BaseTrainingStrategy:
        return None
    src = inspect.getsource(vars(owner)["train_step"])
    if "super().train_step" in src:
        return None
    return "_prepare_model_input" in src or "validation_prepared_input" in src


#: Classes whose own train_step has not been shown to prepare; shrink-only, never grow.
UNVERIFIED_OWN_TRAIN_STEP = {"DiffusionTrainingStrategy"}


def _lying_declarations(classes) -> list[str]:
    bad = []
    for cls in classes:
        owner = next(k for k in cls.__mro__ if "train_step" in vars(k))
        prepares = _own_train_step_prepares(cls)
        if prepares is None or owner.__name__ in UNVERIFIED_OWN_TRAIN_STEP:
            continue
        if prepares != bool(cls.prepares_model_input):
            bad.append(
                f"{cls.__name__}: declares {cls.prepares_model_input}, own train_step prepares={prepares}"
            )
    return bad


def test_every_declaration_matches_the_classs_own_train_step(classes) -> None:
    """A class with its own train_step declares what that step does, so validation can mirror it."""
    assert not _lying_declarations(classes)


def test_a_planted_lying_declaration_is_caught(classes) -> None:
    class Liar(base.BaseTrainingStrategy):
        prepares_model_input = True

        def train_step(self, *a, **k):
            return None

    assert _lying_declarations([*classes, Liar]) == [
        "Liar: declares True, own train_step prepares=False"
    ]


def _representatives(classes) -> list[type]:
    on = next(
        c for c in classes if c.prepares_model_input and c.__name__ not in CONVERSION_OVERRIDES
    )
    off = next(c for c in classes if not c.prepares_model_input)
    return [on, off, *(c for c in classes if c.__name__ in CONVERSION_OVERRIDES)]


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name, classes, bend_side, monkeypatch) -> None:
    seat, make = MUTANTS[name]
    impl = h.REAL_PREPARE
    if seat == "train_step":
        monkeypatch.setattr(base.BaseTrainingStrategy, "train_step", make())
    elif seat == "validation":
        monkeypatch.setattr(mm, "validation_prepared_input", make())
    else:
        impl = make()
    wrong = []
    for cls in _representatives(classes):
        for phase, cfg in itertools.product(h.PHASES, CONFIGS):
            if not h.in_scope(cls, phase, cfg):
                continue
            facts = h.facts(cls, phase, cfg)
            try:
                got = h.observe(cls, phase, cfg, impl)
            except Exception as err:  # a mutant that crashes disagrees too
                got = type(err).__name__
            if got != bend_side[facts]:
                wrong.append(facts)
    assert wrong, f"{name} agrees with the proven model on every case"


_PREPARING = ("validation_prepared_input(", "_prepare_model_input(")


def _validation_prepares(cls, start: int = 0) -> bool:
    """Whether the class's resolved validation_step reaches the preparation, following super()."""
    for i, owner in enumerate(cls.__mro__[start:], start):
        if "validation_step" in vars(owner):
            src = method_source(vars(owner)["validation_step"])
            if any(call in src for call in _PREPARING):
                return True
            return (
                "super(" in src and ").validation_step(" in src and _validation_prepares(cls, i + 1)
            )
    return False


#: Classes that declare why their validation builds the model input itself; shrink-only.
VALIDATION_CARVE_OUT = {
    "ConcreteDistillationStrategy", "ConcreteMotionMetaTrainingStrategy", "ConcretePMAVarNetStrategy",
    "ConcreteVFADMMStrategy", "ConcreteVirtualFiducialStrategy", "DiffusionTrainingStrategy",
    "ComplexKspaceDiffusionStrategy",
    "ScoreFieldTomographyStrategy",
    "HRFManifoldDiffusionStrategy", "HamiltonianAcquisitionStrategy", "MAEPretrainingStrategy",
    "MultiContrastContrastiveStrategy", "PairedSynthesisStrategy", "RiemannianBlochDiffusionStrategy",
    "SE3EquivariantNavigatorStrategy",
    "TeichmullerColdDiffusionStrategy", "TrajectoryReconstructionStrategy", "BlochManifoldDPSStrategy",
}  # fmt: skip


def _silent_skips(classes) -> list[str]:
    """Classes that train on prepared input, skip it at validation, and say nothing about why."""
    bad = []
    for cls in classes:
        if not cls.prepares_model_input or _own_train_step_prepares(cls) is False:
            continue
        reason = cls.validation_skips_input_preparation
        prepares = _validation_prepares(cls)
        if reason:
            mro = cls.__mro__
            owner = next(k for k in mro if "validation_step" in vars(k))
            definer = next(k for k in mro if vars(k).get("validation_skips_input_preparation"))
            if mro.index(owner) < mro.index(definer):
                bad.append(f"{cls.__name__}: skip reason inherited past its own validation_step")
                continue
        if not prepares and not reason:
            bad.append(f"{cls.__name__}: validation skips the preparation, undeclared")
        if prepares and reason:
            bad.append(f"{cls.__name__}: declares a skip but its validation prepares")
    return bad


def _carve_out_owners(classes) -> set[str]:
    return {
        k.__name__
        for c in classes
        for k in c.__mro__
        if vars(k).get("validation_skips_input_preparation")
    }


def test_no_validation_silently_skips_the_preparation_training_runs(classes) -> None:
    assert not _silent_skips(classes)


def test_the_declared_skips_are_the_pinned_carve_out(classes) -> None:
    owners = _carve_out_owners(classes)
    assert owners <= VALIDATION_CARVE_OUT, owners - VALIDATION_CARVE_OUT


def test_a_planted_undeclared_carve_out_is_caught() -> None:
    class Extra(base.BaseTrainingStrategy):
        validation_skips_input_preparation = "not on the pinned list"

    assert _carve_out_owners([Extra]) - VALIDATION_CARVE_OUT == {"Extra"}


def test_a_planted_inherited_reason_is_caught() -> None:
    class Parent(base.BaseTrainingStrategy):
        validation_skips_input_preparation = "builds its input from noise"

        def validation_step(self, input_batch, target_batch, **kwargs):
            return None

    class Child(Parent):
        def validation_step(self, input_batch, target_batch, **kwargs):
            return self.env.generator(input_batch)

    assert _silent_skips([Parent]) == []
    assert _silent_skips([Child]) == ["Child: skip reason inherited past its own validation_step"]


def test_a_planted_silent_skip_is_caught() -> None:
    class Skips(base.BaseTrainingStrategy):
        def validation_step(self, input_batch, target_batch, **kwargs):
            return self.env.generator(input_batch)

    class Declared(Skips):
        validation_skips_input_preparation = "builds its input from noise"

    class Stale(base.BaseTrainingStrategy):
        validation_skips_input_preparation = "claims a skip"

        def validation_step(self, input_batch, target_batch, **kwargs):
            return mm.validation_prepared_input(self, input_batch)

    assert _silent_skips([Skips]) == ["Skips: validation skips the preparation, undeclared"]
    assert _silent_skips([Declared]) == []
    assert _silent_skips([Stale]) == ["Stale: declares a skip but its validation prepares"]

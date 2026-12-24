"""Training and validation metric selection match the proven Bend model.

The real ``_extract_metrics_from_config`` runs on a metrics namespace carrying every
schema ``compute_*`` flag (drawn on/off) and, in some cases, a ``compute`` list drawn
from registered metrics, their aliases, case variants and junk names. The real
``validation_metric_set`` runs on the same block plus a drawn
``validation.scoring.compute`` for a real strategy class, whose emitted and universal
keys decide which names it owns. Registration, the canonical metric and ownership are
read from the live registry and handed to Bend as facts.
"""

from __future__ import annotations

import functools
import logging
import random
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

import spectramr.core.metrics  # noqa: F401  (registers the metrics)
from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.config.schemas.validation import ValidationScoringConfigSchema
from spectramr.core.metrics.flag_map import schema_flag_to_metric
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.types import ValidationMetricsConfig
from spectramr.core.metrics.validation_names import is_emitted
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    MetricsMixin,
    universal_validation_keys,
)
from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
    validation_metric_set,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "measure" / "metric_selection" / "model.bend"
FLAGS = schema_flag_to_metric()
N_CASES = 200
RAISE = "RAISE"
DEFAULTS = {f: MetricsConfigSchema.model_fields[f].default is True for f in FLAGS}


class _DictForm(dict):
    """The legacy ``{name: on}`` form of ``validation.scoring.compute``; ``declared`` is
    the name list it was drawn from, in order, and is what the model is told."""

    declared: list[str]


Case = tuple[list[str], dict[str, bool], list[str] | _DictForm | None, type]


def _dict_form(rng: random.Random, declared: list[str], off: list[str]) -> _DictForm:
    form = _DictForm()
    for n in [*declared, None]:
        for o in [x for x in off if x not in form and x not in declared and rng.random() < 0.5]:
            form[o] = False
        if n is not None:
            form[n] = True
    form.declared = declared
    return form


@functools.cache
def _strategies() -> list[type]:
    """Real strategy classes with distinct (emitted, universal) ownership."""
    seen: dict[tuple, type] = {}
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        cls = getattr(__import__(module, fromlist=[name]), name)
        emitted = frozenset(getattr(cls.capabilities, "emitted_metrics", frozenset()) or ())
        seen.setdefault((emitted, universal_validation_keys(cls)), cls)
    return list(seen.values())


def _owned(cls: type) -> list[str]:
    emitted = getattr(cls.capabilities, "emitted_metrics", frozenset()) or frozenset()
    return sorted({*emitted, *universal_validation_keys(cls)})


def _cases(seed: int = 0) -> list[Case]:
    rng = random.Random(seed)
    registered = sorted(MetricsRegistry.list_available())[:30]
    listable = [*registered, "PSNR", "Ssim", "psnr_typo"]
    strategies = _strategies()
    out: list[Case] = []
    for i in range(N_CASES):
        cls = rng.choice(strategies)
        p_on = rng.choice([0.0, 0.05, 0.3])
        flags = {f: rng.random() < p_on for f in FLAGS}
        names = [] if i % 2 else [rng.choice(listable) for _ in range(rng.randint(1, 4))]
        pool = [*registered[:8], *_owned(cls), "PSNR", "not_a_metric"]
        scoring = rng.choice([None, None, [], [rng.choice(pool) for _ in range(rng.randint(1, 3))]])
        if i % 5 == 4:
            # The dict form, through the schema that loads it; False entries name metrics.
            drawn = list(dict.fromkeys(rng.choice(pool) for _ in range(rng.randint(0, 3))))
            scoring = _dict_form(rng, drawn, registered[:8])
        out.append((names, flags, scoring, cls))
    out.append(([], DEFAULTS, None, strategies[0]))  # an undeclared block: the default
    return out


def _metrics_ns(names: list[str], flags: dict[str, bool]) -> SimpleNamespace:
    return SimpleNamespace(compute=names or None, **flags)


def _canon(name: str) -> str:
    return MetricsRegistry._canonical(name) if MetricsRegistry.is_registered(name) else name


def _train(case: Case) -> list[str] | str:
    names, flags, _, _ = case
    try:
        return MetricsMixin._extract_metrics_from_config(
            SimpleNamespace(), _metrics_ns(names, flags)
        )
    except ValueError:
        return RAISE


def _validation(case: Case) -> list[str] | str:
    names, flags, scoring, cls = case
    if isinstance(scoring, _DictForm):
        block = ValidationScoringConfigSchema(compute=dict(scoring))
    else:
        block = SimpleNamespace(compute=scoring)
    config = SimpleNamespace(
        validation=SimpleNamespace(scoring=block),
        metrics=_metrics_ns(names, flags),
    )
    try:
        return list(validation_metric_set(config, cls).registry)
    except ValueError:
        return RAISE


def _bend_program(cases: list[Case]) -> tuple[str, dict[str, int]]:
    ids: dict[str, int] = {}
    canon: dict[str, int] = {}

    def nid(n: str) -> int:
        return ids.setdefault(n, len(ids))

    def cid(n: str) -> int:
        return canon.setdefault(_canon(n), len(canon))

    reg = MetricsRegistry.is_registered

    def owner(n: str, cls: type) -> str:
        if reg(n):
            return "M.Registered{}"
        emitted = getattr(cls.capabilities, "emitted_metrics", frozenset()) or frozenset()
        if is_emitted(n, emitted, universal=universal_validation_keys(cls)):
            return "M.Emitted{}"
        return "M.Unowned{}"

    def call(names, flags, scoring, cls) -> str:
        ns = ", ".join(f"M.Name{{{nid(n)}, {cid(n)}, {bend_bool(reg(n))}}}" for n in names)
        fs = ", ".join(
            f"M.Flag{{{nid(m)}, {bend_bool(flags[f])}, {bend_bool(reg(m))}}}"
            for f, m in FLAGS.items()
        )
        if scoring is None:
            sc = "M.Inherit{}"
        else:
            scoring = scoring.declared if isinstance(scoring, _DictForm) else scoring
            vs = ", ".join(f"M.VName{{{nid(n)}, {cid(n)}, {owner(n, cls)}}}" for n in scoring)
            sc = f"M.Declared{{[{vs}]}}"
        return f"[out(M.select([{ns}], [{fs}])), out(M.vselect({sc}, [{ns}], [{fs}]))]"

    defs = (
        "def out(p: M.Pick) -> +List<U32>:\n  match p:\n"
        "    case M.Chosen{+xs}:\n      xs\n    case M.Raise{}:\n      [4294967295]\n"
    )
    calls = [call(*c) for c in cases]
    return cases_program(calls, defs=defs, returns="List<List<+List<U32>>>"), ids


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[list[list[str] | str]]:
    text, ids = _bend_program(_cases())
    raw = bend_cases("metric_selection", text, model=MODEL)
    names = {v: k for k, v in ids.items()}
    return [[RAISE if r == [4294967295] else [names[i] for i in r] for r in row] for row in raw]


def test_training_selection_matches_the_proven_model(bend_side) -> None:
    assert_agrees(_cases(), _train, [b[0] for b in bend_side], show=3)


def test_validation_selection_matches_the_proven_model(bend_side) -> None:
    assert_agrees(_cases(), _validation, [b[1] for b in bend_side], show=3)


def test_both_defaults_are_the_one_the_model_selects_for_an_undeclared_block(bend_side) -> None:
    """``from_dict(None)`` and an undeclared ``metrics`` block measure the same set."""
    undeclared = bend_side[-1][0]
    assert MetricsMixin._extract_metrics_from_config(SimpleNamespace(), MetricsConfigSchema()) == (
        undeclared
    )
    assert [m.name for m in ValidationMetricsConfig.from_dict(None).metrics] == undeclared


def test_cases_cover_every_route(bend_side) -> None:
    cases = _cases()
    train = [b[0] for b in bend_side]
    val = [b[1] for (_, _, sc, _), b in zip(cases, bend_side, strict=True) if sc]
    assert RAISE in train and [] in train and any(t not in (RAISE, []) for t in train)
    assert RAISE in val and any(v not in (RAISE, []) for v in val)
    assert any(c[2] is None for c in cases) and any(c[2] == [] for c in cases)
    assert len({tuple(_owned(c)) for c in _strategies()}) > 1
    forms = [(c[2], b[1]) for c, b in zip(cases, bend_side, strict=True)]
    forms = [(f, v) for f, v in forms if isinstance(f, _DictForm)]
    assert any(False in f.values() and v not in (RAISE, []) for f, v in forms), "dict form"
    assert any(f and not f.declared for f, _ in forms), "a dict form that switches all off"


def _dangling(case: Case) -> list[str]:
    """Enabled flags naming no registered metric, from the facts the model receives."""
    names, flags, _, _ = case
    if names:
        return []
    return sorted(f for f, m in FLAGS.items() if flags[f] and not MetricsRegistry.is_registered(m))


def _warnings(caplog, receiver: SimpleNamespace, case: Case) -> list[str]:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=MetricsMixin.__module__):
        MetricsMixin._extract_metrics_from_config(receiver, _metrics_ns(case[0], case[1]))
    return [r.getMessage() for r in caplog.records if "compute_* flag" in r.getMessage()]


def test_a_dangling_flag_the_model_skips_is_reported_once(caplog) -> None:
    """The flag the model drops as unregistered is named in one warning per run, not silently."""
    cases = [c for c in _cases() if _train(c) != RAISE]
    assert any(_dangling(c) for c in cases) and any(not _dangling(c) for c in cases)
    for case in cases:
        receiver = SimpleNamespace()
        first = _warnings(caplog, receiver, case)
        if _dangling(case):
            assert len(first) == 1 and all(f in first[0] for f in _dangling(case)), case
        else:
            assert first == [], case
        assert _warnings(caplog, receiver, case) == [], "the warning repeats within one run"


@pytest.mark.parametrize("block", [{}, {"compute": ["psnr"]}, None, "psnr"])
def test_a_metrics_block_that_is_no_schema_object_is_refused(block) -> None:
    """A raw dict or a missing block refuses on both paths; it never selects nothing."""
    with pytest.raises(TypeError):
        MetricsMixin._extract_metrics_from_config(SimpleNamespace(), block)
    config = SimpleNamespace(validation=SimpleNamespace(scoring=None), metrics=block)
    with pytest.raises(TypeError):
        validation_metric_set(config, _strategies()[0])


def _lenient_list(case: Case) -> list[str] | str:
    names, _, _, _ = case
    if not names:
        return _train(case)
    return [n for n in names if MetricsRegistry.is_registered(n)]


def _repeats_kept(case: Case) -> list[str] | str:
    names, _, _, _ = case
    if names and all(MetricsRegistry.is_registered(n) for n in names):
        return list(names)
    return _train(case)


def _invented_default(case: Case) -> list[str] | str:
    """The selector as it stood: nothing selected became [psnr, ssim]."""
    return _train(case) or ["psnr", "ssim"]


def _list_merged(case: Case) -> list[str] | str:
    names, flags, _, _ = case
    picked = _train(case)
    if not names or picked == RAISE:
        return picked
    return [*picked, *(m for m in _train(([], flags, None, case[3])) if m not in picked)]


def _unowned_dropped(case: Case) -> list[str] | str:
    """Validation as it stood for a strategy with no emitted set: unowned names logged."""
    names, flags, scoring, cls = case
    if not scoring:
        return _validation(case)
    return _validation((names, flags, [n for n in scoring if n != "not_a_metric"], cls))


def _false_entries_kept(case: Case) -> list[str] | str:
    """The dict form read by its keys: a ``{name: False}`` entry is scored."""
    names, flags, scoring, cls = case
    if not isinstance(scoring, _DictForm):
        return _validation(case)
    return _validation((names, flags, list(scoring), cls))


@pytest.mark.parametrize("mutant", [_lenient_list, _repeats_kept, _invented_default, _list_merged])
def test_planted_training_mutation_is_caught(mutant, bend_side) -> None:
    assert [mutant(c) for c in _cases()] != [b[0] for b in bend_side]


@pytest.mark.parametrize("mutant", [_unowned_dropped, _false_entries_kept])
def test_planted_validation_mutation_is_caught(mutant, bend_side) -> None:
    assert [mutant(c) for c in _cases()] != [b[1] for b in bend_side]


@pytest.mark.parametrize("surface", ["metrics", "scoring"])
@pytest.mark.parametrize("cohort", ["kspace_filling", None])
def test_the_kspace_filling_cohort_is_refused_kspace_error(surface: str, cohort) -> None:
    """Cohort membership gates the refusal (outside the proven model, so pinned here)."""
    cls = _strategies()[0]

    def config(name: str) -> SimpleNamespace:
        return SimpleNamespace(
            workflow=SimpleNamespace(cohort=cohort),
            metrics=_metrics_ns([name] if surface == "metrics" else [], {}),
            validation=SimpleNamespace(
                scoring=SimpleNamespace(compute=[name] if surface == "scoring" else None)
            ),
        )

    validation_metric_set(config("psnr"), cls)
    if cohort is None:
        validation_metric_set(config("kspace_error"), cls)
        return
    with pytest.raises(ValueError, match="may not declare kspace_error"):
        validation_metric_set(config("kspace_error"), cls)

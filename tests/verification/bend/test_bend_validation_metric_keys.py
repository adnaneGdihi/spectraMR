"""The validation keys a monitor resolves against match the proven Bend model, for every strategy.

For every class in ``TrainingStrategyFactory.STRATEGY_CLASS_PATHS`` and a finite set of declared
configs, the live ``validation_metric_set`` gives the registry set, the live
``validation_emits_rung_keys_only`` the rung flag and ``resolve_cascade_levels`` the ladder. The
keys are rendered ``[val_]<m>``, ``[val_]<m>_<R>x`` and ``[val_]<m>_mean`` in either namespace,
and the live ``resolve_metric_key`` (``early_stop_monitor_candidates`` read first-hit) picks the key
each monitor reads. Two laws hold of the code itself: a monitor reads only its own key (the same
metric and form, in either ``val_`` namespace), and it resolves iff that key is emitted. Bend gets the declared list itself, not the registry set, so a metric the
Python side adds or drops shows up as a disagreement. Key spelling is the test's rendering, not
read off an executed ``validation_step``.
"""

from __future__ import annotations

import functools
import itertools
import json
import shutil
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT

import spectramr.core.metrics  # noqa: F401  (registers the metrics)
from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.infrastructure.services import metric_keys
from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
    validation_metric_set,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "measure" / "validation_metric_keys" / "model.bend"
METRICS = ["psnr", "ssim", "hfen", "nmse"]
DECLARED = [["psnr"], ["psnr", "ssim"], ["ssim", "hfen"]]
LADDERS = [None, [2, 4]]
UNDERSAMPLING = [None, SimpleNamespace(acceleration=4)]
#: Monitor forms: bare, a rung (none is ever stripped or added), the cascade mean.
FORMS: list[int | str | None] = [None, 2, 4, 8, 32, "mean"]
MONITORS = [(p, m, f) for p in (True, False) for m in range(len(METRICS)) for f in FORMS]
MISSING = 0


@functools.cache
def _classes() -> list[type]:
    out = []
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        out.append(getattr(__import__(module, fromlist=[name]), name))
    return out


def _config(declared: list[str], ladder, undersampling) -> SimpleNamespace:
    cascade = SimpleNamespace(levels=ladder)
    return SimpleNamespace(
        metrics=SimpleNamespace(compute=list(declared)),
        validation=SimpleNamespace(scoring=None, cascade=cascade),
        undersampling=undersampling,
    )


CONFIGS = list(itertools.product(range(len(DECLARED)), range(len(LADDERS)), UNDERSAMPLING))


def _render(p: bool, m: int, f) -> str:
    base = ("val_" if p else "") + METRICS[m]
    return base if f is None else f"{base}_mean" if f == "mean" else f"{base}_{f}x"


def _code(p: bool, m: int, f) -> int:
    form = 1 if f is None else 2 if f == "mean" else 100 + int(f)
    return int(p) * 100000 + m * 1000 + form


def _keys(names, rungs: bool, p: bool, levels) -> list[tuple[bool, int, object]]:
    ids = [METRICS.index(n) for n in names]
    if not rungs:
        return [(p, m, None) for m in ids]
    mean = ["mean"] if levels else []
    return [(p, m, f) for m in ids for f in [*(int(r) for r in levels), *mean]]


def _facts(cls, cfg, metric_set=validation_metric_set, rung_flag=None):
    registry = metric_set(cfg, cls).registry
    rungs = (rung_flag or cls.validation_emits_rung_keys_only)(cfg)
    return registry, bool(rungs), tuple(int(r) for r in resolve_cascade_levels(cfg.validation))


def _python_side(cls, cfg, p: bool, **mut) -> list[int]:
    registry, rungs, levels = _facts(cls, cfg, **mut)
    keys = _keys(registry, rungs, p, levels)
    by_text = {_render(*k): _code(*k) for k in keys}
    hits = [metric_keys.resolve_metric_key(_render(*mon), by_text) for mon in MONITORS]
    return [MISSING if h is None else by_text[h] for h in hits]


def _bend_name(p: bool, m: int, f) -> str:
    form = "M.Bare{}" if f is None else "M.Mean{}" if f == "mean" else f"M.Rung{{{f}}}"
    return f"M.Name{{{'True' if p else 'False'}{{}}, {m}, {form}}}"


@functools.cache
def _worlds() -> dict[tuple, int]:
    """Distinct Bend inputs (declared ids, rung flag, namespace, ladder) -> index."""
    worlds: dict[tuple, int] = {}
    for cls in _classes():
        for d, lad, us in CONFIGS:
            cfg = _config(DECLARED[d], LADDERS[lad], us)
            rungs = bool(cls.validation_emits_rung_keys_only(cfg))
            levels = tuple(int(r) for r in resolve_cascade_levels(cfg.validation))
            for p in (True, False):
                worlds.setdefault((d, rungs, p, levels), len(worlds))
    return worlds


def _bend_program() -> str:
    calls = []
    for d, rungs, p, levels in _worlds():
        ids = ", ".join(str(METRICS.index(n)) for n in DECLARED[d])
        es = (
            f"M.emit([{ids}], {'True' if rungs else 'False'}{{}}, {'True' if p else 'False'}{{}}, "
            f"[{', '.join(map(str, levels))}])"
        )
        calls += [f"out(M.resolve({_bend_name(*mon)}, {es}))" for mon in MONITORS]
    return (
        "import Base\nimport ./model.bend as M\n\n"
        "def form(f: M.Form) -> U32:\n  match f:\n    case M.Bare{}:\n      1\n"
        "    case M.Rung{+r}:\n      (100 + r : U32)\n    case M.Mean{}:\n      2\n\n"
        "def pre(p: Bool) -> U32:\n  match p:\n    case True{}:\n      100000\n"
        "    case False{}:\n      0\n\n"
        "def out(h: M.Hit) -> U32:\n  match h:\n    case M.Found{+n}:\n      match n:\n"
        "        case M.Name{+p, +m, +f}:\n          (pre(p) + m * 1000 + form(f) : U32)\n"
        f"    case M.Missing{{}}:\n      {MISSING}\n\n"
        "def main() -> List<U32>:\n  [" + ", ".join(calls) + "]\n"
    )


@pytest.fixture(scope="module")
def bend_side(tmp_path_factory, run_bend) -> dict[tuple, list[int]]:
    work = tmp_path_factory.mktemp("validation_metric_keys")
    shutil.copy(MODEL, work / "model.bend")
    (work / "cases.bend").write_text(_bend_program())
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    flat = json.loads(proc.stdout.strip().splitlines()[-1])
    n = len(MONITORS)
    return {w: flat[i * n : (i + 1) * n] for w, i in _worlds().items()}


def _expected(cls, d, lad, us, p, bend_side) -> list[int]:
    cfg = _config(DECLARED[d], LADDERS[lad], us)
    rungs = bool(cls.validation_emits_rung_keys_only(cfg))
    levels = tuple(int(r) for r in resolve_cascade_levels(cfg.validation))
    return bend_side[(d, rungs, p, levels)]


def _disagreements(bend_side, classes=None, **mut) -> list:
    bad = []
    for cls in classes or _classes():
        for (d, lad, us), p in itertools.product(CONFIGS, (True, False)):
            cfg = _config(DECLARED[d], LADDERS[lad], us)
            got = _python_side(cls, cfg, p, **mut)
            want = _expected(cls, d, lad, us, p, bend_side)
            bad += [
                (cls.__name__, d, lad, us, p, MONITORS[i])
                for i in range(len(got))
                if got[i] != want[i]
            ]
    return bad


def test_python_matches_the_proven_model(bend_side) -> None:
    bad = _disagreements(bend_side)
    assert not bad, bad[:5]


def test_cases_cover_every_route(bend_side) -> None:
    flags = {
        bool(c.validation_emits_rung_keys_only(_config(["psnr"], None, us)))
        for c in _classes()
        for us in UNDERSAMPLING
    }
    assert flags == {True, False}, "both rung-flag outcomes from live classes"
    exact = via_prefix = via_namespace_add = rung = mean = undeclared_missing = (
        rung_world_bare_missing
    ) = 0
    rung_monitor_missing = 0
    for (d, rungs, _p, _levels), outs in bend_side.items():
        for (mp, m, f), h in zip(MONITORS, outs, strict=True):
            declared = METRICS[m] in DECLARED[d]
            if h == MISSING:
                undeclared_missing += not declared
                rung_monitor_missing += declared and not rungs and f in (2, 8, 32)
                rung_world_bare_missing += declared and rungs and f is None
                continue
            hp, hf = h // 100000, h % 1000
            exact += h == _code(mp, m, f)
            via_prefix += mp and not hp and hf == _code(False, m, f) % 1000
            via_namespace_add += (not mp) and bool(hp) and hf == _code(False, m, f) % 1000
            rung += hf > 100
            mean += hf == 2
    counts = [
        exact,
        via_prefix,
        via_namespace_add,
        rung,
        mean,
        undeclared_missing,
        rung_world_bare_missing,
        rung_monitor_missing,
    ]
    assert all(counts), counts


def _bare_reads_easiest_rung(monitor_key: str) -> list[str]:
    out = _LIVE_CANDIDATES(monitor_key)
    return out if monitor_key.endswith(("x", "_mean")) else [*out, f"{monitor_key}_2x"]


def _prefix_not_stripped(monitor_key: str) -> list[str]:
    return [
        c
        for c in _LIVE_CANDIDATES(monitor_key)
        if c.startswith("val_") or not monitor_key.startswith("val_")
    ]


def _strip_added(monitor_key: str) -> list[str]:
    out = _LIVE_CANDIDATES(monitor_key)
    for suffix in ("_2x", "_8x", "_32x"):
        if monitor_key.endswith(suffix):
            out.append(monitor_key.removesuffix(suffix))
    return out


def _namespace_one_way(monitor_key: str) -> list[str]:
    return [
        c
        for c in _LIVE_CANDIDATES(monitor_key)
        if monitor_key.startswith("val_") or not c.startswith("val_")
    ]


_LIVE_CANDIDATES = metric_keys.early_stop_monitor_candidates


def _adds_psnr(cfg, cls):
    chosen = validation_metric_set(cfg, cls)
    return SimpleNamespace(registry=tuple(dict.fromkeys([*chosen.registry, "psnr"])))


_MUTANTS = {
    "bare_reads_easiest_rung": ("candidates", _bare_reads_easiest_rung),
    "prefix_not_stripped": ("candidates", _prefix_not_stripped),
    "cascade_strip_added": ("candidates", _strip_added),
    "namespace_one_way": ("candidates", _namespace_one_way),
    "rung_flag_ignored": ("rung_flag", lambda cfg: False),
    "undeclared_metric_added": ("metric_set", _adds_psnr),
}


@pytest.mark.parametrize("mutant", sorted(_MUTANTS))
def test_planted_python_mutant_is_caught(mutant, bend_side, monkeypatch) -> None:
    kind, fn = _MUTANTS[mutant]
    mut = {}
    if kind == "candidates":
        monkeypatch.setattr(metric_keys, "early_stop_monitor_candidates", fn)
    else:
        mut[kind] = fn
    assert _disagreements(bend_side, **mut), mutant


def test_registry_metrics_are_real() -> None:
    assert all(MetricsRegistry.is_registered(m) for m in METRICS)


def _laws_violations(bend_side, classes=None, **mut) -> tuple[list, list]:
    """Cases breaking ``monitor_reads_only_its_own_key`` / ``monitor_resolves_iff_its_key_is_emitted``."""
    reads_other, resolution = [], []
    for cls in classes or _classes():
        for (d, lad, us), p in itertools.product(CONFIGS, (True, False)):
            cfg = _config(DECLARED[d], LADDERS[lad], us)
            registry, rungs, levels = _facts(cls, cfg, **mut)
            emitted = {(k[1], k[2]) for k in _keys(registry, rungs, p, levels)}
            for mon, got in zip(MONITORS, _python_side(cls, cfg, p, **mut), strict=True):
                own = (mon[1], mon[2])
                if got != MISSING and got % 100000 != _code(False, *own) % 100000:
                    reads_other.append((cls.__name__, d, lad, us, p, mon))
                if (got != MISSING) != (own in emitted):
                    resolution.append((cls.__name__, d, lad, us, p, mon))
    return reads_other, resolution


def test_a_monitor_reads_only_its_own_key_and_resolves_iff_it_is_emitted(bend_side) -> None:
    reads_other, resolution = _laws_violations(bend_side)
    assert not reads_other, reads_other[:5]
    assert not resolution, resolution[:5]


@pytest.mark.parametrize(
    "mutant", ["cascade_strip_added", "namespace_one_way", "bare_reads_easiest_rung"]
)
def test_planted_mutant_breaks_a_law_on_the_code(mutant, bend_side, monkeypatch) -> None:
    monkeypatch.setattr(metric_keys, "early_stop_monitor_candidates", _MUTANTS[mutant][1])
    assert any(_laws_violations(bend_side)), mutant


def test_val_loss_is_emitted_on_both_default_validation_paths() -> None:
    """``val_loss`` is the training objective written by ``ModelValidationMixin`` and ``MetricsMixin`` alike."""
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        emitted_validation_keys,
    )
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    config = _config(["psnr"], None, None)
    for cls in (
        ReconstructionTrainingStrategy,
        *(c for c in _classes() if c.validation_step is MetricsMixin.validation_step),
    ):
        assert "val_loss" in emitted_validation_keys(config, cls), cls.__name__

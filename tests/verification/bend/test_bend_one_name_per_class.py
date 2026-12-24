"""One name per class: the proven checker, run on each live surface, reports nothing.

The ``name_resolution`` law set proves a checker (``M.violations``): a name is reported
when it is not exempt and another non-exempt name of its surface builds the same class.
Here each live surface is lowered to (name, class) entries, the class read from the path
production builds through, and the exempt names are today's shrink-only ratchet
(``tests/architecture/baselines/one_name_per_class.txt``). The surfaces come from the
one-name census (``_name_surfaces_live``), not from a second census, and the checker
with nothing exempt must reproduce that census's many-to-one names.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
from bend_toolchain import BEND_ROOT, cases_program, run_cases

from tests.architecture import _name_ratchet, _name_surfaces_live
from tests.architecture._fitness_lib import BASELINE_DIR

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "name_resolution" / "model.bend"
BASELINE = _name_ratchet.load(BASELINE_DIR / "one_name_per_class.txt")


@dataclass(frozen=True)
class Surface:
    name: str
    entries: dict[str, object]  # config name -> the class production builds for it
    exempt: frozenset[str]  # names the ratchet records as debt


def _exempt(*prefixes: str) -> frozenset[str]:
    """Names the baseline lists under any of ``prefixes`` (``alias x[n]`` / ``m2o x: C <- n``)."""
    out = set()
    for line in BASELINE:
        if line.startswith(prefixes):
            out.add(
                line.rsplit(" <- ", 1)[1] if " <- " in line else line.split("[", 1)[1].split("]")[0]
            )
    return frozenset(out)


def _loss_entries(with_fields: bool) -> dict[str, object]:
    from spectramr.models.losses import weights
    from spectramr.models.losses.registry import LossRegistry as L

    names = [*L._custom_losses, *weights.NAME_ALIASES]
    if with_fields:
        for _, section in weights._lambda_sections():
            names += [f for f in section.model_fields if f.startswith("lambda_")]
    built = {n: L.get_loss_class(weights.canonical_loss_name(n)) for n in names}
    return {n: c for n, c in built.items() if c is not None}


@pytest.fixture(scope="module")
def surfaces() -> dict[str, Surface]:
    inputs = _name_surfaces_live.live_inputs()
    from spectramr.core.metrics.registry import MetricsRegistry as M
    from spectramr.models.factories.model_factory import ModelFactory

    creator = ModelFactory()._model_creator
    loss_exempt = _exempt("alias loss_registry[", "alias src/spectramr/models/losses/weights.py")
    strategies = inputs["strategies"]
    return {
        "loss": Surface("loss", _loss_entries(False), loss_exempt),
        "metric": Surface(
            "metric",
            {n: M._metrics[M._canonical(n)] for n in M._metrics},
            _exempt("alias metrics_registry["),
        ),
        "model": Surface(
            "model",
            {n: creator.generator_kwargs_route(n)[1] for n in inputs["generators"]},
            _exempt("m2o model_factory.generator: "),
        ),
        "strategy": Surface(
            "strategy",
            {n: _name_surfaces_live._strategy_class(p) for n, p in strategies.items()},
            _exempt("m2o strategy: "),
        ),
        **{
            f"registry:{name}": Surface(
                name, {n: target(v) for n, v in mapping.items()}, _exempt(f"m2o {name}: ")
            )
            for name, (mapping, target) in inputs["registries"].items()
            if name not in {"loss", "metric"}  # checked above, aliases included
        },
        "discriminator": Surface(
            "discriminator",
            {n: creator._registry.get_discriminator_class(n) for n in inputs["discriminators"]},
            _exempt("m2o model_factory.discriminator: "),
        ),
        # The legacy lambda_<x> fields declare the same classes the loss lists do.
        "loss_with_fields": Surface("loss_with_fields", _loss_entries(True), loss_exempt),
    }


def _class_key(c: object) -> object:
    """Class identity; a degradation's target is a tuple of implementations (as the census)."""
    return tuple(id(o) for o in c) if isinstance(c, tuple) else id(c)


def _violations(runs: list[tuple[Surface, frozenset[str]]], run_bend, tmp) -> list[list[str]]:
    """``M.violations(entries, exempt)`` for each run, through the proven model.

    ``M.other`` counts only entries of the class it asks about, so a surface is checked
    one class at a time: the same verdict, at the cost of the largest class squared.
    """
    calls, names = [], []
    for s, exempt in runs:
        ids = {n: k for k, n in enumerate(sorted(s.entries))}
        cls_ids: dict[object, int] = {}
        groups: dict[int, list[str]] = {}
        for n, c in sorted(s.entries.items()):
            groups.setdefault(cls_ids.setdefault(_class_key(c), len(cls_ids)), []).append(n)
        row = []
        for g, members in groups.items():
            es = ", ".join(f"M.Entry{{{ids[n]}, {g}}}" for n in members)
            # Only the group's own names can be asked about, so its exempt ids suffice.
            exc = ", ".join(str(ids[n]) for n in members if n in exempt)
            row.append(f"M.violations([{es}], [{exc}])")
        calls.append(f"[{', '.join(row)}]")
        names.append({v: k for k, v in ids.items()})
    work = tmp / "one_name"
    work.mkdir(exist_ok=True)
    text = cases_program(calls, returns="List<List<+List<U32>>>")
    raw = run_cases(run_bend, work, text, model=MODEL)
    return [sorted(nm[i] for g in row for i in g) for nm, row in zip(names, raw, strict=True)]


@pytest.fixture(scope="module")
def reported(surfaces, run_bend, tmp_path_factory) -> dict[str, list[str]]:
    runs = [(s, s.exempt) for s in surfaces.values()]
    out = _violations(runs, run_bend, tmp_path_factory.mktemp("checker"))
    return dict(zip(surfaces, out, strict=True))


@pytest.mark.parametrize("surface", ["loss", "metric", "model", "strategy", "discriminator"])
def test_one_name_per_class_holds_beyond_the_ratchet(surface, surfaces, reported) -> None:
    assert surfaces[surface].entries, f"{surface}: empty surface; the law would be vacuous"
    assert not reported[surface], (
        f"{surface}: a second name for a class the ratchet does not record: {reported[surface][:10]}"
    )


def test_one_name_per_class_holds_on_every_census_registry(surfaces, reported) -> None:
    registries = [k for k in surfaces if k.startswith("registry:")]
    assert len(registries) >= 12, registries
    bad = {k: reported[k][:5] for k in registries if reported[k]}
    assert not bad, f"a second name for a class the ratchet does not record: {bad}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Counterexample: canonical_loss_name strips lambda_, so 70 schema fields "
        "lambda_<x> build the class the loss-list name <x> builds (lambda_l1 and l1 both "
        "build L1Loss). The one-name ratchet records no such entry: a detector gap. Owned "
        "by the lambda_* -> loss lists corpus migration."
    ),
)
def test_lambda_fields_are_not_a_second_name(reported) -> None:
    assert not reported["loss_with_fields"], reported["loss_with_fields"][:10]


def test_checker_with_nothing_exempt_is_the_census(surfaces, run_bend, tmp_path) -> None:
    """Nothing exempt, the proven checker reports exactly the census's many-to-one names."""
    pure = [k for k in surfaces if k not in {"loss", "metric", "loss_with_fields"}]
    got = _violations([(surfaces[k], frozenset()) for k in pure], run_bend, tmp_path)
    for key, names in zip(pure, got, strict=True):
        census = _name_surfaces_live.many_to_one(key, surfaces[key].entries, lambda c: c)
        assert names == sorted(line.rsplit(" <- ", 1)[1] for line in census), key


def _plant_second_name(s: Surface) -> tuple[Surface, frozenset[str]]:
    name = min(n for n in s.entries if n not in s.exempt)
    return Surface(s.name, {**s.entries, f"{name}_again": s.entries[name]}, s.exempt), s.exempt


def _drop_one_class_exemptions(s: Surface) -> tuple[Surface, frozenset[str]]:
    """The baseline lines of one many-named class removed while its names remain."""
    exempt = sorted(s.exempt & set(s.entries))
    cls = next(
        s.entries[n] for n in exempt if sum(c is s.entries[n] for c in s.entries.values()) > 1
    )
    return s, s.exempt - {n for n, c in s.entries.items() if c is cls}


# The loss registry has no exempt many-named class left (its aliases were deleted), so the
# dropped-exemption plant only has a subject on the model surface.
@pytest.mark.parametrize(
    ("plant", "surface"),
    [
        (_plant_second_name, "loss"),
        (_plant_second_name, "model"),
        (_drop_one_class_exemptions, "model"),
    ],
)
def test_planted_second_name_is_reported(
    plant: Callable[[Surface], tuple[Surface, frozenset[str]]],
    surface,
    surfaces,
    run_bend,
    tmp_path,
) -> None:
    """A new alias, or a baseline line dropped while its alias stays, turns the law red."""
    (got,) = _violations([plant(surfaces[surface])], run_bend, tmp_path)
    assert got

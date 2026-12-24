"""``dc_plan_from_kwargs`` matches the proven ``construct/dc_selection`` model.

Every classified input is enumerated: each noise source plus an illegal one, use_dc,
every live VALID_DC_METHODS entry plus an unknown method, every "no DC" spelling and
an absent declaration, the backbone owning DC or not, the log state declared true,
false or never, a guard radius and target width present or not, and a forward process that
acquires on the grid or off it. The default is the live schema default. Corpus arms (the
off-grid ones too) are replayed through the PLAN fact extractor.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, REPO, assert_agrees, assert_covers

from spectramr.config.schemas.physics import DEFAULT_DC_METHOD
from spectramr.infrastructure.physics import dc_plan as dp
from spectramr.infrastructure.physics.coil_basis import NOISE_SIGMA_SOURCES
from spectramr.infrastructure.physics.data_consistency import OFF_GRID_DC_METHODS, VALID_DC_METHODS
from spectramr.infrastructure.physics.dc_settings import (
    DC_SSOT_KEYS,
    DISABLED_DC_SPELLINGS,
    is_disabled_dc_method,
    noise_sigma_source,
    resolve_effective_dc,
)
from spectramr.infrastructure.validation.plan_facts.dc import DCFact
from spectramr.infrastructure.validation.plan_facts.intents import (
    declared_dc_method_is_built_in_its_noise_basis as intent,
)
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "dc_selection" / "model.bend"
ORDER = list(intent._ORDER)
PLANS = list(intent._PLANS)
BASES = {None: 0, "committed": 1, "identity": 2}
UNDECLARED = object()
SPELLINGS = [None, *sorted(DISABLED_DC_SPELLINGS)]
DECOYS = ["simple", "Hard"]  # unknown to the registry, one near-miss by case
METHODS = [*sorted(VALID_DC_METHODS | OFF_GRID_DC_METHODS), *DECOYS, *SPELLINGS, UNDECLARED]
REFUSAL_BASE = 1000  # a built layer is 10 * method + basis, always below this
CASES = list(
    itertools.product(
        [*sorted(NOISE_SIGMA_SOURCES), "measured"],
        [True, False],
        METHODS,
        [False, True],
        [None, False, True],
        [False, True],
        [False, True],
        [None, False, "no"],
        [False, True],
    )
)
# (exception type, message pattern) -> the refusal constructor it is.
REFUSALS = [
    ("ValueError", "dc_noise_sigma_source=", "BadSource"),
    ("ValueError", "unknown dc_method=", "BadMethod"),
    ("ValueError", "blends on linear k-space", "NeedsLogState"),
    ("ConfigurationError", "runs its own hard data consistency", "NotHard"),
    ("ValueError", "clamps in a known noise basis", "GuardNoSigma"),
    ("ValueError", "needs physics.data_consistency.guard_radius", "GuardNoRadius"),
    ("ValueError", re.escape(dp.LOG_SCALED_REFUSAL), "GuardLogged"),
    ("ValueError", "needs target_channels", "NoTarget"),
    ("ValueError", "wiener_learnable_beta must be a bool", "BetaNotBool"),
    ("ValueError", "wiener_learnable_beta is read only by", "BetaUnread"),
    ("ValueError", "enforces off-grid trajectory samples", "OffGridOnGrid"),
    ("ValueError", "is a grid-domain data-consistency method", "GridOnOffGrid"),
]


def _code_of_plan(layer: str | None, basis: str | None, owned: bool) -> int:
    if owned:
        return REFUSAL_BASE + PLANS.index("ByBackbone")
    if layer is None:
        return REFUSAL_BASE + PLANS.index("Off")
    return 10 * ORDER.index(intent.METHODS[layer]) + BASES[basis]


def _code_of_refusal(kind: str, message: str) -> int:
    hits = [c for k, pat, c in REFUSALS if k == kind and re.search(pat, message)]
    assert len(hits) == 1, (kind, message)
    return REFUSAL_BASE + PLANS.index(hits[0])


def _kwargs(case) -> dict:
    src, on, method, _, _, rad, _, beta, _ = case
    kw = {"use_dc": on, "dc_noise_sigma_source": src}
    if beta is not None:
        kw["wiener_learnable_beta"] = beta
    if method is not UNDECLARED:
        kw["dc_method"] = method
    if rad:
        kw["dc_guard_radius"] = 3.0
    return kw


def python_side(case, plan=dp.dc_plan_from_kwargs) -> int:
    _, _, _, owns, log, _, tgt, _, og = case
    try:
        p = plan(
            _kwargs(case),
            backbone_owns_dc=owns,
            log_scaled=log,
            target_channels_known=tgt,
            off_grid=og,
        )
    except Exception as exc:
        return _code_of_refusal(type(exc).__name__, str(exc))
    return _code_of_plan(p.layer, p.basis, p.backbone_owned)


def fact_of(case) -> DCFact:
    src, on, method, owns, log, rad, tgt, beta, og = case
    declared = method is not UNDECLARED
    return DCFact(
        use_dc=on,
        declared=None if not declared or method is None else str(method),
        has_declaration=declared,
        disabled_spelling=declared and is_disabled_dc_method(method),
        default=DEFAULT_DC_METHOD,
        backbone_owns_dc=owns,
        log_scaled=log,
        guard_radius_declared=rad,
        target_channels_known=tgt,
        sigma_source=src,
        wiener_learnable_beta=beta,
        off_grid=og,
    )


def _arms() -> list[Path]:
    root = REPO / "experiments/inprogress/kspace_filling"
    named = [
        root / "relaunch_c0/experiment_11_c0.yaml",
        root / "relaunch_c0/experiment_11_c0_dc_hard.yaml",
        root / "relaunch_c0/experiment_11_c0_dc_wiener_fixed_beta.yaml",
        root / "coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
        root / "experiment_11b_diff_varnet.yaml",
        root / "experiment_11_kspace_cold_diffusion_radial.yaml",
        root / "experiment_11_kspace_cold_diffusion_spiral.yaml",
        root / "nc_graph/experiment_43_nc_control_gridded.yaml",
    ]
    pool = sorted(p for p in tracked_yamls(root) if "kspace_cold_diffusion" in p.read_text())
    return named + random.Random(20261120).sample([p for p in pool if p not in named], 15)


@pytest.fixture(scope="module")
def arm_facts() -> list[tuple[Path, DCFact]]:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts.dc import dc_fact

    out = []
    for path in _arms():
        fact = dc_fact(TrainingSettings.from_yaml(str(path)))
        assert fact is not None and not fact.errors, (path, fact)
        out.append((path, fact))
    return out


def _arm_python(f: DCFact) -> int:
    if f.refusal is not None:
        kind, _, message = f.refusal.partition(": ")
        return _code_of_refusal(kind, message)
    return _code_of_plan(*f.plan)


def _program(calls: list[str]) -> str:
    chunks = [calls[i : i + 500] for i in range(0, len(calls), 500)]
    return (
        "import Base\nimport ./DCS.bend as DCS\n\n"
        + intent.PRELUDE
        + "\ndef code(p: DCS.Plan) -> U32:\n  match p:\n"
        "    case DCS.Builds{+m, +b}:\n      U32.add(U32.mul(dcs_midx(m), 10), dcs_bidx(b))\n"
        + "\n".join(f"    case DCS.{c}{{}}:\n      {REFUSAL_BASE + i}" for i, c in enumerate(PLANS))
        + "\n"
        + "".join(  # one def per chunk: a single list literal this long overflows the stack
            f"\ndef part{k}() -> List<U32>:\n  [" + ", ".join(f"code({c})" for c in chunk) + "]\n"
            for k, chunk in enumerate(chunks)
        )
        + "\ndef main() -> List<List<U32>>:\n  ["
        + ", ".join(f"part{k}()" for k in range(len(chunks)))
        + "]\n"
    )


@pytest.fixture(scope="module")
def bend_run(bend_cases):
    """``bend_run(name, calls)``: the model's code for each ``DCS.plan(...)`` call."""

    def run(name: str, calls: list[str]) -> list[int]:
        parts = bend_cases(name, _program(calls), model=MODEL, as_name="DCS.bend")
        return [x for part in parts for x in part]

    return run


@pytest.fixture(scope="module")
def bend_side(bend_run, arm_facts) -> tuple[list[int], list[int]]:
    calls = [intent.plan_call(fact_of(c)) for c in CASES] + [
        intent.plan_call(f) for _, f in arm_facts
    ]
    out = bend_run("dc_selection", calls)
    return out[: len(CASES)], out[len(CASES) :]


def test_the_model_vocabulary_is_the_live_one() -> None:
    assert set(intent.METHODS) == set(VALID_DC_METHODS | OFF_GRID_DC_METHODS)
    assert set(intent.SOURCES) == set(NOISE_SIGMA_SOURCES)
    assert set(dp.GUARD_NOISE_BASIS) <= set(NOISE_SIGMA_SOURCES)


def test_the_case_vocabulary_is_the_live_one() -> None:
    """A method added to Python without a case here turns this red."""
    swept = {m for m in METHODS if isinstance(m, str) and m not in DECOYS}
    live = VALID_DC_METHODS | OFF_GRID_DC_METHODS | set(SPELLINGS) - {None}
    assert swept == live, (sorted(swept ^ live))
    assert None in METHODS and UNDECLARED in METHODS
    assert not set(DECOYS) & live


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, python_side, bend_side[0])



def _decoy(kw: dict) -> dict:
    """A model_kwargs value for every DC key ``kw`` declares, each disagreeing with it."""
    other = {"use_dc": not kw["use_dc"], "dc_noise_sigma_source": "measured", "dc_guard_radius": None}
    if "dc_method" in kw:
        other["dc_method"] = "soft" if kw["dc_method"] != "soft" else "hard"
    return {k: other[k] for k in kw if k in other}


def _settings_forms(case):
    """``(settings, source)``: the case on each settings shape a production caller passes.

    The physics block as a mapping (predict's raw config) and as an object (TrainingSettings)
    over a model_kwargs that disagrees on every key it declares, and model_kwargs alone.
    """
    kw = {k: v for k, v in _kwargs(case).items() if k in dict(DC_SSOT_KEYS)}
    block = {field: kw[k] for k, field in DC_SSOT_KEYS if k in kw}
    model = {"model_kwargs": _decoy(kw)}
    yield {"model": model, "physics": {"data_consistency": block}}, "physics"
    yield (
        SimpleNamespace(
            model=SimpleNamespace(**model),
            physics=SimpleNamespace(data_consistency=SimpleNamespace(**block)),
        ),
        "physics",
    )
    yield {"model": {"model_kwargs": kw}, "physics": {}}, "model_kwargs"


def settings_side(case, settings) -> tuple[int, dict, str]:
    """``dc_layer_plan`` over ``resolve_effective_dc`` on a settings-shaped input."""
    _, _, _, owns, log, rad, tgt, beta, og = case
    resolved = resolve_effective_dc(settings)
    try:
        p = dp.dc_layer_plan(
            resolved,
            backbone_owns_dc=owns,
            log_scaled=log,
            guard_radius_declared=rad,
            target_channels_known=tgt,
            sigma_source=noise_sigma_source(settings),
            wiener_learnable_beta=beta,
            off_grid=og,
        )
    except Exception as exc:
        return _code_of_refusal(type(exc).__name__, str(exc)), resolved.values, resolved.source
    return _code_of_plan(p.layer, p.basis, p.backbone_owned), resolved.values, resolved.source


def test_settings_shaped_input_matches_the_proven_model(bend_side) -> None:
    """The physics block wins over model_kwargs, which supply the values only without it."""
    bad = []
    for c, b in zip(CASES, bend_side[0], strict=True):
        kw = {k: v for k, v in _kwargs(c).items() if k in dict(DC_SSOT_KEYS)}
        for settings, source in _settings_forms(c):
            got = settings_side(c, settings)
            if got != (b, kw, source):
                bad.append((c, source, got, b))
    assert not bad, bad[:5]


def test_corpus_settings_resolve_as_their_generator_kwargs() -> None:
    """On each replayed arm, the TrainingSettings answer is the resolved-kwargs answer."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    bad = []
    for path in _arms():
        settings = TrainingSettings.from_yaml(str(path))
        kw = resolve_generator_kwargs(settings, model_cls=KSpaceColdDiffusionGenerator)
        a = resolve_effective_dc(settings)
        b = resolve_effective_dc({"model": {"model_kwargs": kw}})
        if (a.enabled, a.method, noise_sigma_source(settings)) != (
            b.enabled,
            b.method,
            noise_sigma_source({"model": {"model_kwargs": kw}}),
        ):
            bad.append((path.name, a, b))
    assert not bad, bad

def test_corpus_arms_match_the_proven_model(bend_side, arm_facts) -> None:
    bad = [(p.name, _arm_python(f), b) for (p, f), b in zip(arm_facts, bend_side[1], strict=True)
           if _arm_python(f) != b]  # fmt: skip
    assert not bad, bad


def test_cases_cover_every_route(bend_side, arm_facts) -> None:
    seen = set(bend_side[0])
    assert_covers(seen, {REFUSAL_BASE + i for i in range(len(PLANS))}, "refusal")
    assert_covers(seen, {10 * ORDER.index(m) for m in intent.METHODS.values() if m != "Guard"})
    guard = 10 * ORDER.index("Guard")  # never built without a basis
    assert {guard + 1, guard + 2} <= seen
    arms = {_arm_python(f) for _, f in arm_facts}
    for m, b in (("Guard", 1), ("Guard", 2), ("WienerGain", 0), ("Hard", 0), ("NufftSample", 0)):
        assert 10 * ORDER.index(m) + b in arms, (m, b)
    assert REFUSAL_BASE + PLANS.index("ByBackbone") in arms


def _mutant(tweak):
    def plan(kwargs, **kw):
        kwargs, kw = tweak(dict(kwargs), dict(kw))
        return dp.dc_plan_from_kwargs(kwargs, **kw)

    return plan


def _undeclared_to(kw: dict, value) -> dict:
    return kw if "dc_method" in kw else {**kw, "dc_method": value}


MUTANTS = {
    "disabled_ignored": lambda a, k: ({**a, "use_dc": True}, k),
    "no_dc_spelling_builds_default": lambda a, k: (
        {x: v for x, v in a.items() if x != "dc_method" or not is_disabled_dc_method(v)}, k),
    "bad_source_ignored": lambda a, k: (
        {**a, "dc_noise_sigma_source": "estimate"} if a["dc_noise_sigma_source"] not in NOISE_SIGMA_SOURCES
        else a, k),
    "unknown_falls_to_default": lambda a, k: (
        {x: v for x, v in a.items() if x != "dc_method" or v not in {"simple", "Hard"}}, k),
    "declared_replaced_by_default": lambda a, k: (
        {**a, "dc_method": DEFAULT_DC_METHOD} if a.get("dc_method") in VALID_DC_METHODS else a, k),
    "undeclared_builds_nothing": lambda a, k: (_undeclared_to(a, "none"), k),
    "owner_ignored": lambda a, k: (a, {**k, "backbone_owns_dc": False}),
    "owner_admits_any_method": lambda a, k: (
        {**a, "dc_method": "hard"} if k["backbone_owns_dc"] and a.get("dc_method") in VALID_DC_METHODS
        else a, k),
    "log_gate_dropped": lambda a, k: (a, {**k, "log_scaled": bool(k["log_scaled"])}),
    "guard_admits_log": lambda a, k: (
        a, {**k, "log_scaled": False if a.get("dc_method") == "whitened_guard" and k["log_scaled"]
            else k["log_scaled"]}),
    "guard_radius_not_required": lambda a, k: ({**a, "dc_guard_radius": 3.0}, k),
    "fsdc_without_target": lambda a, k: (a, {**k, "target_channels_known": True}),
    "wiener_knob_read_by_any_method": lambda a, k: (
        {x: v for x, v in a.items() if x != "wiener_learnable_beta" or a.get("dc_method") == "wiener_gain"}, k),
    "off_grid_method_accepted_on_grid": lambda a, k: (
        a, {**k, "off_grid": k["off_grid"] or a.get("dc_method") == "nufft_sample"}),
    "grid_method_accepted_off_grid": lambda a, k: (
        a, {**k, "off_grid": k["off_grid"] and a.get("dc_method") == "nufft_sample"}),
    "non_bool_knob_admitted": lambda a, k: (
        {x: v for x, v in a.items() if x != "wiener_learnable_beta" or isinstance(v, bool)}, k),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutation_is_caught(name: str, bend_side) -> None:
    assert [python_side(c, plan=_mutant(MUTANTS[name])) for c in CASES] != bend_side[0]


@pytest.mark.parametrize(
    "table",
    [
        {"committed": "committed", "whitened": "committed"},  # guard_basis_swapped
        {**dp.GUARD_NOISE_BASIS, "estimate": "identity"},  # guard_admits_estimate
    ],
)
def test_planted_guard_basis_mutation_is_caught(table, bend_side, monkeypatch) -> None:
    monkeypatch.setattr(dp, "GUARD_NOISE_BASIS", table)
    assert [python_side(c) for c in CASES] != bend_side[0]


def test_planted_hard_needing_the_log_state_is_caught(bend_side, monkeypatch) -> None:
    monkeypatch.setattr(dp, "LINEAR_DOMAIN_DC_METHODS", dp.VALID_DC_METHODS)
    assert [python_side(c) for c in CASES] != bend_side[0]


def test_a_fact_with_an_unknown_source_renders_bad_source() -> None:
    assert intent.plan_call(replace(fact_of(CASES[0]), sigma_source="measured")).startswith(
        "DCS.plan(DCS.BadSrc{}"
    )


def test_planted_off_grid_vocabulary_dropped_is_caught(bend_side, monkeypatch) -> None:
    monkeypatch.setattr(dp, "OFF_GRID_DC_METHODS", frozenset())
    assert [python_side(c) for c in CASES] != bend_side[0]


def test_planted_off_grid_basis_from_the_grid_rule_is_caught(bend_side) -> None:
    def plan(kwargs, **kw):
        p = dp.dc_plan_from_kwargs(kwargs, **kw)
        if p.layer != "nufft_sample":
            return p
        return replace(p, basis=dp.GUARD_NOISE_BASIS.get(kwargs["dc_noise_sigma_source"]))

    assert [python_side(c, plan=plan) for c in CASES] != bend_side[0]


def test_planted_lowering_of_the_off_grid_method_to_unknown_is_caught(bend_run, monkeypatch) -> None:
    cases = [c for c in CASES if c[2] == "nufft_sample"]
    want = [python_side(c) for c in cases]
    monkeypatch.setattr(
        intent, "METHODS", {k: v for k, v in intent.METHODS.items() if k != "nufft_sample"}
    )
    got = bend_run("lowered", [intent.plan_call(fact_of(c)) for c in cases])
    assert want != got


def _floor_plan(method: str, floor: object) -> dp.DCPlan:
    return dp.dc_plan_from_kwargs(
        {"dc_method": method, "dc_noise_sigma_source": "estimate", "wiener_floor": floor},
        backbone_owns_dc=False,
        log_scaled=False,
        target_channels_known=True,
    )


@pytest.mark.parametrize("floor", sorted(dp.VALID_WIENER_FLOORS))
def test_wiener_floor_is_admitted_only_under_wiener_gain(floor: str) -> None:
    """Outside the proven scope (LAWS.bend "NOT covered"), so pinned here in Python."""
    assert _floor_plan("wiener_gain", floor).layer == "wiener_gain"
    assert _floor_plan("hard", None).layer == "hard"
    with pytest.raises(ValueError, match="wiener_floor is read only by dc_method='wiener_gain'"):
        _floor_plan("hard", floor)


@pytest.mark.parametrize("method", ["wiener_gain", "hard"])
def test_an_unknown_wiener_floor_is_refused(method: str) -> None:
    with pytest.raises(ValueError, match="wiener_floor='none' is not one of"):
        _floor_plan(method, "none")

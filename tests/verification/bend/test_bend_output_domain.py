"""The generator's output domain is decided as the proven Bend model decides it.

One law set (``verification/bend/dispatch/output_domain``) proves ``resolve_output_domain``.
Here the same facts go through it over a finite space drawn from the live model registry
and legacy tables, holding every route, and through live arms via the PLAN fact
extractor (``plan_facts.output_domain``).
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from bend_toolchain import BEND_ROOT, REPO, cases_program, run_cases

from spectramr.infrastructure.training.utils import domain_inference as di
from spectramr.infrastructure.validation.plan_facts.intents.output_domain_decided_by_declaration import (
    decide_call,
)
from spectramr.infrastructure.validation.plan_facts.output_domain import (
    OutputDomainFact,
    output_domain_fact,
)
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "dispatch" / "output_domain"
REFUSED = "refused"
#: The model's Tier constructors in declaration order, by the Python tier they stand for.
TIERS = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5}
DOMS = ("image", "kspace")
IN = "experiments/inprogress"
C0 = f"{IN}/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
NAMED_ARMS = {
    "c0": C0,
    "coil_agnostic": f"{IN}/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
    # Loss domain kspace over an image backbone (P4): the VF shape the ruling keeps.
    "vf": f"{IN}/vf/experiment_vf_tto_v2.yaml",
    "image_declared": f"{IN}/diffusion/baseline_m4raw_ddpm.yaml",
    "default": f"{IN}/geomamba_ulf/baselines/baseline_mamba_unet.yaml",
    "physics_flag": f"{IN}/efficiency/experiment_96_model_pruning_&_quantization.yaml",
    "kspace_declared": f"{IN}/cold_diffusion/experiment_12_physics_cold_diffusion.yaml",
    "kspace_table": f"{IN}/physics_driven/experiment_38_parallel_imaging_deep_sense.yaml",
    "kspace_loader": f"{IN}/conditioning/recon_field_conditioned_v1.yaml",
    # A model registering several domains, with no target_domain to pick one.
    "ambiguous": f"{IN}/10_paradigms/exp_02_fourier_neural_operator.yaml",
}
#: A third-party baseline arm; it loads only where its plugin submodule is checked out.
PLUGIN_ARM = f"{IN}/kspace_filling/baseline_cdiffmr.yaml"
LIVE_SAMPLE = 40
ROUTES = {
    "declared_image", "declared_kspace", "unknown", "registered_image", "registered_kspace",
    "listed_kspace", "listed_image", "physics", "loader_kspace", "loader_image", "default",
}  # fmt: skip

#: Data blocks with the loader facts each is stated to give: (serves k-space, image coil mode).
DATA = {
    "image_loader": ({"dataset_type": "image"}, (False, False)),
    # An image loader serves no k-space whatever its normalisation flag says.
    "image_normalised": ({"dataset_type": "image", "normalize": True}, (False, False)),
    "kspace_loader": ({"dataset_type": "kspace"}, (True, False)),
    "coil_image": ({"dataset_type": "kspace", "mode": "rss_image"}, (False, True)),
    "legacy_coil_image": ({"dataset_type": "kspace", "flat_mode": "rss_image"}, (False, True)),
    "declared_kspace": ({"dataset_type": "", "output": "kspace"}, (True, False)),
    "fields_declared": ({"dataset_type": "", "output": "kspace", "set": {"output"}}, (True, False)),
    "fields_defaulted": ({"dataset_type": "", "output": "kspace", "set": set()}, (False, False)),
    "silent": ({"dataset_type": ""}, (False, False)),
}
TARGETS = (None, "image", "KSpace", "complex", "")
LOSSES = ("image", "kspace", "complex_image")
#: physics.kspace.enable_kspace_recon, or no physics block at all.
RECON = (False, True, None)
_TIER_NAMES = ("Declared", "Registered", "Listed", "PhysicsRecon", "LoaderServes", "Default")
#: Model names per (registration, k-space table, image table), stated here rather than read
#: through registration_of, so a wrong production classification cannot move both sides.
#: The two _c6_ entries are planted registrations (no capabilities; a non-domain value).
NAMES = {
    ("absent", False, False): ("", "no_such_model", "_c6_bare"),
    ("absent", False, True): ("afi_ratio_cnn",),
    ("absent", True, False): ("diff_nufft",),
    ("ambiguous", False, False): ("c_mno_operator", "_c6_latent"),
    ("ambiguous", False, True): ("cross_attention_oracle_unet",),
    ("image", False, False): ("ac_ivae",),
    ("image", False, True): ("configurable_unet",),
    ("image", True, False): ("jfe_varnet",),
    ("kspace", False, False): ("artifact_robust_generator",),
    ("kspace", True, False): ("kspace_cold_diffusion",),
}


@pytest.fixture(scope="module", autouse=True)
def _registry():
    from spectramr.models.capabilities import ModelCapabilities
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    planted = {
        "_c6_bare": {"capabilities": None},
        "_c6_latent": {"capabilities": ModelCapabilities(output_domain="latent")},
    }
    MODEL_REGISTRY.update(planted)
    yield
    for name in planted:
        MODEL_REGISTRY.pop(name, None)


Case = tuple[Any, str, Any, str, Any]


def _ns(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**kw)


def _config(case: Case, route: str | None = None) -> SimpleNamespace:
    """A config stand-in; ``route`` rides along so a mutant can pick its route without deciding."""
    target, name, recon, data, loss = case
    block, _ = DATA[data]
    data_ns = _ns(
        dataset_type=block["dataset_type"],
        processing=_ns(enable_kspace_normalization=block.get("normalize", False)),
    )
    if "mode" in block:
        data_ns.coils = _ns(processing_mode=block["mode"])
    if "flat_mode" in block:
        data_ns.coil_processing_mode = block["flat_mode"]
    if "output" in block:
        data_ns.domain = _ns(output=block["output"])
        if "set" in block:
            data_ns.domain.model_fields_set = block["set"]
    return _ns(
        route=route,
        model=_ns(model_type=name, target_domain=target),
        data=data_ns,
        physics=None if recon is None else _ns(kspace=_ns(enable_kspace_recon=recon)),
        losses=_ns(policy=_ns(output_domain=loss)),
    )


def _as_dict(value: Any) -> Any:
    """The same config as nested mappings, the other shape the decision reads."""
    if isinstance(value, SimpleNamespace):
        return {k: _as_dict(v) for k, v in vars(value).items()}
    return value


@pytest.fixture(scope="module")
def finite() -> list[tuple[Case, OutputDomainFact]]:
    """Every case with its facts as the case states them (not read through production).

    Targets and data cross every name with no loss domain; the loss domains cross the
    undeclared target, where the loss domain could decide if anything let it.
    """
    out = []
    for (reg, lk, li), names in NAMES.items():
        for name, recon, data in itertools.product(names, RECON, DATA):
            serves, coil = DATA[data][1]
            for target, loss in [(t, None) for t in TARGETS] + [(None, x) for x in LOSSES]:
                fact = OutputDomainFact(
                    target, reg, lk, li, bool(recon), serves, coil, loss, None, None
                )
                out.append(((target, name, recon, data, loss), fact))
    return out


#: The mapping-shaped twin of each case that has no declared-field set to carry.
def _dict_cases(finite) -> list[tuple[dict, OutputDomainFact]]:
    return [
        (_as_dict(_config(c)), f) for c, f in finite if "set" not in DATA[c[3]][0] and c[4] is None
    ]


def _route(f: OutputDomainFact) -> str:
    if isinstance(f.target, str):
        return f"declared_{f.target.lower()}" if f.target.lower() in DOMS else "unknown"
    if f.registration in DOMS:
        return f"registered_{f.registration}"
    for flag, route in (
        (f.listed_kspace, "listed_kspace"),
        (f.listed_image, "listed_image"),
        (f.kspace_recon, "physics"),
        (f.loader_serves_kspace, "loader_kspace"),
        (f.image_coil_mode, "loader_image"),
    ):
        if flag:
            return route
    return "default"


def _decision(config: Any) -> str:
    """The production decision, read from the module so a monkeypatched mutant is what runs."""
    from spectramr.domain.exceptions import ConfigurationError

    try:
        d = di.resolve_output_domain(config)
    except ConfigurationError:
        return REFUSED
    return f"{d.domain}/{d.tier}"


def _of_fact(f: OutputDomainFact) -> str:
    return REFUSED if f.refusal is not None else f"{f.domain}/{f.tier}"


def _bend_outcomes(facts: list[OutputDomainFact], run_bend, work: Path) -> list[str]:
    defs = (
        "def tier(t: OD.Tier) -> U32:\n  match t:\n"
        + "".join(f"    case OD.{c}{{}}:\n      {i}\n" for i, c in enumerate(_TIER_NAMES))
        + "\ndef dom(d: OD.Dom) -> U32:\n  match d:\n    case OD.Image{}:\n      0\n"
        "    case OD.Kspace{}:\n      10\n\n"
        "def out(r: OD.Out) -> U32:\n  match r:\n    case OD.Decided{+d, +t}:\n"
        "      (dom(d) + tier(t) : U32)\n    case OD.Refused{}:\n      99\n"
    )
    calls = (f"out({decide_call(f)})" for f in facts)
    text = cases_program(calls, defs=defs, imports=("./model.bend as OD",))
    raw = run_cases(run_bend, work, text, model=LAW_DIR / "model.bend")
    tiers = {i: t for t, i in TIERS.items()}
    return [REFUSED if r == 99 else f"{DOMS[r // 10]}/{tiers[r % 10]}" for r in raw]


def _live_arms() -> list[str]:
    arms = sorted(
        str(p.relative_to(REPO)) for p in tracked_yamls(REPO / IN) if "archive" not in p.parts
    )
    picked = random.Random(0).sample(arms, min(LIVE_SAMPLE, len(arms)))
    return sorted({*picked, *NAMED_ARMS.values(), PLUGIN_ARM})


@pytest.fixture(scope="module")
def live() -> list[tuple[str, OutputDomainFact]]:
    from spectramr.config.settings import TrainingSettings

    rows = []
    for arm in _live_arms():
        try:
            settings = TrainingSettings.from_yaml(REPO / arm)
        except Exception:  # an unloadable arm decides nothing; the load gate owns it
            continue
        rows.append((arm, output_domain_fact(settings)))
    return rows


@pytest.fixture(scope="module")
def bend_side(finite, live, run_bend, tmp_path_factory) -> list[str]:
    facts = [f for _, f in finite] + [f for _, f in live] + [f for _, f in _dict_cases(finite)]
    return _bend_outcomes(facts, run_bend, tmp_path_factory.mktemp("output_domain"))


def test_python_matches_the_proven_model(finite, live, bend_side) -> None:
    dicts = _dict_cases(finite)
    python = [_decision(_config(c)) for c, _ in finite] + [_of_fact(f) for _, f in live]
    python += [_decision(d) for d, _ in dicts]
    labels = [c for c, _ in finite] + [a for a, _ in live] + [("dict", d) for d, _ in dicts]
    bad = [(c, p, b) for c, p, b in zip(labels, python, bend_side, strict=True) if p != b]
    assert not bad, bad[:5]


def test_the_extractor_reads_the_facts_each_case_states(finite) -> None:
    """The PLAN fact extractor, run on each config, reads the facts the case states."""
    read = [output_domain_fact(_config(c)) for c, _ in finite]
    bad = [
        (c, r)
        for (c, f), r in zip(finite, read, strict=True)
        if (r.target, r.registration, r.listed_kspace, r.listed_image, r.kspace_recon,
            r.loader_serves_kspace, r.image_coil_mode, r.loss_domain)
        != (f.target, f.registration, f.listed_kspace, f.listed_image, f.kspace_recon,
            f.loader_serves_kspace, f.image_coil_mode, f.loss_domain) or r.errors
    ]  # fmt: skip
    assert not bad, bad[:3]


def test_cases_cover_every_route(finite, live) -> None:
    assert {_route(f) for _, f in finite} == ROUTES
    assert any(f.registration == "ambiguous" and not isinstance(f.target, str) for _, f in finite)
    assert len(live) >= 30
    by_arm = dict(live)
    for key, arm in NAMED_ARMS.items():
        assert arm in by_arm, f"named arm {key} did not load: {arm}"
    c0, vf = by_arm[NAMED_ARMS["c0"]], by_arm[NAMED_ARMS["vf"]]
    assert (c0.domain, c0.tier, c0.registration) == ("kspace", 2, "kspace")
    assert (vf.domain, vf.tier, str(vf.loss_domain).lower()) == ("image", 4, "kspace")
    # No arm takes ``listed_kspace``; the finite cases above hold it.
    assert {_route(f) for _, f in live} == ROUTES - {"unknown", "listed_kspace"}
    assert by_arm[NAMED_ARMS["ambiguous"]].registration == "ambiguous"


def _wrap(when, then):
    """A mutant of the decision that answers ``then(config)`` where ``when(config)`` holds."""
    real = di.resolve_output_domain

    def resolve(config):
        return then(config) if when(config) else real(config)

    return resolve


def _target(c) -> Any:
    return c.model.target_domain


def _flip(route: str):
    """Answer the other domain on ``route``, at the same tier; every other route is kept."""

    def then(c):
        real = _REAL(c)
        return _D("image" if real.domain == "kspace" else "kspace", real.tier)

    return _wrap(lambda c: c.route == route, then)


_REAL = di.resolve_output_domain


def _first_of_tuple(model_type: str) -> str | None:
    from spectramr.models.registry import MODEL_REGISTRY

    caps = (MODEL_REGISTRY.get(model_type) or {}).get("capabilities")
    domain = getattr(caps, "output_domain", None)
    domain = domain[0] if isinstance(domain, tuple) else domain
    return domain if domain in DOMS else None


_D = di.OutputDomainDecision
_MUTANTS = {
    **{f"flip_{r}": ("resolve_output_domain", lambda r=r: _flip(r)) for r in sorted(ROUTES - {"unknown"})},
    # The resolver before this law set: an unknown target_domain fell through.
    "unknown_falls_through": ("resolve_output_domain", lambda: _wrap(
        lambda c: isinstance(_target(c), str) and _target(c).lower() not in DOMS,
        lambda c: _REAL(SimpleNamespace(**{**vars(c), "model": SimpleNamespace(
            model_type=c.model.model_type, target_domain=None)})))),
    # #986: the loss domain read as a tier.
    "loss_domain_is_a_tier": ("resolve_output_domain", lambda: _wrap(
        lambda c: not isinstance(_target(c), str) and c.losses.policy.output_domain in DOMS,
        lambda c: _D(c.losses.policy.output_domain, 3))),
    # The retired P3: the loader's declared output read as the generator's.
    "loader_output_restored_as_p3": ("resolve_output_domain", lambda: _wrap(
        lambda c: not isinstance(_target(c), str)
        and di.registered_output_domain(c.model.model_type) is None
        and getattr(getattr(c.data, "domain", None), "output", None) in DOMS,
        lambda c: _D(c.data.domain.output, 3))),
    "registry_before_target": ("resolve_output_domain", lambda: _wrap(
        lambda c: di.registered_output_domain(c.model.model_type) is not None,
        lambda c: _D(di.registered_output_domain(c.model.model_type), 2))),
    "tuple_read_as_its_first_domain": ("registered_output_domain", lambda: _first_of_tuple),
    "kspace_table_dropped": ("KNOWN_KSPACE_OUTPUT_MODELS", lambda: frozenset()),
    "default_is_kspace": ("resolve_output_domain", lambda: _wrap(
        lambda c: _REAL(c).tier == 7 if not _refuses(c) else False,
        lambda c: _D("kspace", 7))),
}  # fmt: skip


def _refuses(c) -> bool:
    return isinstance(_target(c), str) and _target(c).lower() not in DOMS


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, finite, bend_side, monkeypatch) -> None:
    attr, make = _MUTANTS[name]
    monkeypatch.setattr(di, attr, make())
    python = [_decision(_config(c, _route(f))) for c, f in finite]
    assert python != bend_side[: len(finite)], name


def test_an_unreadable_registration_refuses_rather_than_falling_to_the_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2 unreadable is not tier 2 absent: the cascade raises instead of reaching tier 4."""
    config = SimpleNamespace(
        model=SimpleNamespace(model_type="unet", target_domain=None), data=None, physics=None
    )
    monkeypatch.setitem(sys.modules, "spectramr.models.registry", None)
    with pytest.raises(ImportError, match=r"spectramr\.models\.registry"):
        di.resolve_output_domain(config)

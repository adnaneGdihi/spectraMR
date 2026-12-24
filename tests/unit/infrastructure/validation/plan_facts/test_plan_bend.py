"""A run's ``PLAN.bend`` proves each declared intent, and a planted arm breaks the one it targets.

The facts are built by hand (``plan_cases``) so the tests need no YAML and no strategy
import; the extractor that produces them from a loaded arm is covered in
``test_facts.py``. Tests that run the real kernel are marked ``formal``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts import plan_bend
from spectramr.infrastructure.validation.plan_facts.plan_bend import (
    MODELS,
    check_plan,
    render_plan,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    PLAN_PARTS,
    Theorem,
    render_parts,
)
from tests.unit.infrastructure.validation.plan_facts.plan_cases import (
    PLANTED,
    PLANTED_INPUTS,
    UNSTATED,
)
from tests.unit.infrastructure.validation.plan_facts.plan_cases import kspace as _clean

MODELS_ROOT = Path(__file__).resolve().parents[5] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
C0 = (
    MODELS_ROOT.parents[1]
    / "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"
)

# Every part's helpers, as the batch file carries them.
_PRELUDE = "\n".join(t.prelude for _, t in render_parts(_clean()) if isinstance(t, Theorem))


def test_the_plan_names_one_theorem_per_fact() -> None:
    text, unverified = render_plan(_clean())
    assert unverified == ()
    for fact in PLANTED:
        assert f"def {fact}() ->" in text


def test_an_entry_on_an_undeclared_list_is_unverified_not_proven() -> None:
    facts = _clean()
    entry = ("complex_losses", "l2", "l2", True, None)
    facts = replace(facts, losses=replace(facts.losses, entries=(*facts.losses.entries, entry)))
    text, unverified = render_plan(facts)
    assert unverified == ("declared_losses_reach",)
    assert "L.Unknown{}" not in text


def test_nothing_declared_cannot_prove_the_strategy() -> None:
    facts = _clean()
    strategy = replace(facts.strategy, strategy_class=None, in_table=frozenset())
    text, _ = render_plan(replace(facts, strategy=strategy))
    assert "named(S.select(None{}, None{}" in text and "4294967295" in text


def needs_bend(fn):
    """Runs the real kernel: ``formal``, and skipped where ``bend`` is not installed."""
    return pytest.mark.formal(
        pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")(fn)
    )


@needs_bend
def test_a_clean_arm_is_proven() -> None:
    verdict = check_plan(_clean(), MODELS_ROOT, verdict=False)
    assert verdict.proven, verdict.output


@needs_bend
@pytest.mark.parametrize("fact", sorted(PLANTED))
def test_a_planted_arm_fails_exactly_its_fact(fact: str) -> None:
    verdict = check_plan(PLANTED[fact](_clean()), MODELS_ROOT, verdict=False)
    assert verdict.failed == (fact,), verdict.output


@needs_bend
@pytest.mark.parametrize("case", sorted(PLANTED_INPUTS))
def test_a_planted_input_fails_exactly_its_fact(case: str) -> None:
    fact, plant = PLANTED_INPUTS[case]
    verdict = check_plan(plant(_clean()), MODELS_ROOT, verdict=False)
    assert verdict.failed == (fact,), verdict.output


@needs_bend
def test_an_agreeing_training_mode_is_proven() -> None:
    facts = _clean()
    strategy = replace(facts.strategy, training_mode="ssdu", agree=True)
    verdict = check_plan(replace(facts, strategy=strategy), MODELS_ROOT, verdict=False)
    assert verdict.proven, verdict.output


def test_a_missing_prover_is_partial_not_a_pass(monkeypatch) -> None:
    monkeypatch.setattr(plan_bend, "_bend_binary", lambda: None)
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert verdict.bend_absent and verdict.status == "partial" and not verdict.proven
    assert verdict.unverified == tuple(PLAN_PARTS) and verdict.passed == ()


@needs_bend
def test_the_kernel_proving_every_stated_intent_leaves_an_unstated_one_partial() -> None:
    verdict = check_plan(UNSTATED["declared_losses_reach"](_clean()), MODELS_ROOT)
    assert verdict.failed == () and verdict.unverified == ("declared_losses_reach",)
    assert verdict.status == "partial", verdict.output


def _count_calls(monkeypatch) -> list[str]:
    """Record the file each real ``bend`` call checks; the calls still run."""
    real, seen = subprocess.run, []

    def counting(*args, **kwargs):
        seen.append((Path(kwargs["cwd"]) / "PLAN.bend").read_text())
        return real(*args, **kwargs)

    monkeypatch.setattr(plan_bend.subprocess, "run", counting)
    return seen


@needs_bend
def test_a_proven_plan_is_one_bend_call(monkeypatch) -> None:
    calls = _count_calls(monkeypatch)
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert verdict.proven and verdict.passed == tuple(PLAN_PARTS), verdict.output
    assert len(calls) == 1 and all(f"as {a}\n" in calls[0] for a in MODELS)


@needs_bend
def test_the_split_names_every_refuted_intent_the_batch_stops_short_of(monkeypatch) -> None:
    calls = _count_calls(monkeypatch)
    facts = PLANTED["declared_metrics_measured"](PLANTED["declared_losses_reach"](_clean()))
    verdict = check_plan(facts, MODELS_ROOT)
    batch = verdict.output.split("\n[", 1)[0]
    # Bend stops at the first refuted theorem: the batch alone names only the losses.
    assert "Location: declared_losses_reach" in batch
    assert "declared_metrics_measured" not in batch.split("SOME PROOFS FAIL", 1)[1]
    assert verdict.failed == ("declared_losses_reach", "declared_metrics_measured")
    assert verdict.passed == (
        "strategy_resolves_to_declared",
        "noise_basis_matches_served_coils",
        "network_units_inverted_once_before_dc",
        "declared_dc_method_is_built_in_its_noise_basis",
        "declared_mask_family_is_built",
        "coil_maps_read_only_the_guaranteed_core",
        "output_domain_decided_by_declaration",
        "metric_transform_is_the_declared_one",
        "declared_attention_is_built",
        "declared_model_kwargs_reach_the_constructor",
    ) and not verdict.proven
    assert len(calls) == 1 + len(PLAN_PARTS)
    # Each re-run imports only the model its intent owns.
    for text, part in zip(calls[1:], PLAN_PARTS.values(), strict=True):
        assert re.findall(r"^import \./models/(\w+)\.bend", text, re.M) == [part.alias]


@needs_bend
def test_c0_proves_its_intents() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts import extract_facts

    verdict = check_plan(extract_facts(TrainingSettings.from_yaml(C0)))
    assert (verdict.proven, verdict.failed, verdict.unverified) == (True, (), ()), verdict.output
    assert verdict.passed == (
        "strategy_resolves_to_declared",
        "declared_losses_reach",
        "declared_metrics_measured",
        "noise_basis_matches_served_coils",
        "network_units_inverted_once_before_dc",
        "declared_dc_method_is_built_in_its_noise_basis",
        "declared_mask_family_is_built",
        "coil_maps_read_only_the_guaranteed_core",
        "output_domain_decided_by_declaration",
        "metric_transform_is_the_declared_one",
        "declared_attention_is_built",
        "declared_model_kwargs_reach_the_constructor",
    )


@needs_bend
def test_an_arm_that_declares_no_mask_family_is_partial() -> None:
    """One of the 22 inprogress arms that leave acceleration_type to its default.

    Every theorem it states holds; before Article 5 it read as proven. Its model takes
    coil maps on the default full_input_acs region, so the calibration intent is unverified too.
    """
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts import extract_facts

    arm = (
        MODELS_ROOT.parents[1] / "experiments/inprogress/diffusion/exp_pnp_red_spectral_normed.yaml"
    )
    verdict = check_plan(extract_facts(TrainingSettings.from_yaml(arm)))
    assert verdict.failed == () and verdict.prover_error is None, verdict.output
    assert verdict.unverified == (
        "declared_mask_family_is_built",
        "coil_maps_read_only_the_guaranteed_core",
    )
    assert "no surface declares acceleration_type" in verdict.reasons[verdict.unverified[0]]
    assert "calibration_region is full_input_acs" in verdict.reasons[verdict.unverified[1]]
    assert (verdict.status, verdict.proven) == ("partial", False)


@needs_bend
@pytest.mark.parametrize("name", list(PLAN_PARTS))
def test_each_intent_checks_alone_with_only_its_own_model(name: str, tmp_path: Path) -> None:
    part, theorem = next((p, t) for p, t in render_parts(_clean()) if p.name == name)
    (tmp_path / "models").mkdir()
    shutil.copy(MODELS_ROOT / part.model_rel, tmp_path / "models" / f"{part.alias}.bend")
    prove = plan_bend._Prover(plan_bend._bend_binary(), tmp_path, True)
    assert prove([(part, theorem)], name) == (set(), None), prove.outputs


def _constructors(model: str) -> dict[str, list[str]]:
    """``{type: [constructor, ...]}`` for every ``type X is Data:`` in a model."""
    types = re.findall(r"^type (\w+) is Data:\n((?:  .*\n?)+)", model, re.M)
    return {t: re.findall(r"^  (\w+)\{", body, re.M) for t, body in types}


def _uncovered(prelude: str, models: dict[str, str]) -> set[str]:
    """Model constructors a prelude ``match`` on their type leaves out."""
    owner = {
        f"{alias}.{ctor}": (alias, t)
        for alias, text in models.items()
        for t, ctors in _constructors(text).items()
        for ctor in ctors
    }
    missing: set[str] = set()
    for fn in re.split(r"\n(?=def )", prelude):
        cases = set(re.findall(r"case (\w+\.\w+)\{", fn))
        for alias, t in {owner[c] for c in cases if c in owner}:
            ctors = _constructors(models[alias])[t]
            missing |= {f"{alias}.{c}" for c in ctors} - cases
    return missing


def _models() -> dict[str, str]:
    return {alias: (MODELS_ROOT / rel).read_text() for alias, rel in MODELS.items()}


def test_the_prelude_matches_every_constructor_the_models_define() -> None:
    assert _uncovered(_PRELUDE, _models()) == set()


@pytest.mark.parametrize("alias", sorted(MODELS))
def test_a_constructor_the_prelude_misses_is_named(alias: str) -> None:
    models = _models()
    matched = {c.split(".")[0] for c in re.findall(r"case (\w+)\.\w+\{", _PRELUDE)}
    if alias not in matched:
        pytest.skip(f"the prelude matches on no {alias} type")
    used = next(
        t
        for t, ctors in _constructors(models[alias]).items()
        if any(f"case {alias}.{c}{{" in _PRELUDE for c in ctors)
    )
    planted = re.sub(rf"(^type {used} is Data:\n)", r"\1  Planted{}\n", models[alias], flags=re.M)
    assert _uncovered(_PRELUDE, {**models, alias: planted}) == {f"{alias}.Planted"}


def _args(text: str, start: int) -> list[str]:
    """Top-level arguments of the bracket opening at ``text[start]``."""
    close = {"{": "}", "(": ")", "[": "]", "<": ">"}
    stack, out, cur = [close[text[start]]], [], ""
    for ch in text[start + 1 :]:
        if not stack:
            break
        if ch in close:
            stack.append(close[ch])
        elif ch == stack[-1]:
            stack.pop()
            if not stack:
                break
        elif ch == "," and len(stack) == 1:
            out.append(cur)
            cur = ""
            continue
        cur += ch
    out.append(cur)
    return [a for a in out if a.strip()]


def _arities(model: str) -> dict[str, int]:
    """Field count of every constructor and parameter count of every ``def``."""
    found = {
        m.group(1): len(_args(model, m.end() - 1)) for m in re.finditer(r"^  (\w+)\{", model, re.M)
    }
    found |= {
        m.group(1): len(_args(model, m.end() - 1))
        for m in re.finditer(r"^def (\w+)\(", model, re.M)
    }
    return found


def _misapplied(plan: str, models: dict[str, str]) -> set[str]:
    """``Alias.name`` calls and constructions in a plan whose argument count the model disowns."""
    arity = {alias: _arities(text) for alias, text in models.items()}
    bad: set[str] = set()
    for m in re.finditer(r"\b(\w+)\.(\w+)([{(])", plan):
        alias, name = m.group(1), m.group(2)
        known = alias in arity and name in arity[alias]
        if known and len(_args(plan, m.end() - 1)) != arity[alias][name]:
            bad.add(f"{alias}.{name}")
    return bad


def _plan_with_every_input() -> str:
    facts = _clean()
    facts = replace(facts, strategy=replace(facts.strategy, training_mode="ssdu", agree=True))
    return render_plan(facts)[0]


def test_every_rendered_call_matches_the_model_signature() -> None:
    plan = _plan_with_every_input()
    assert {"S.select", "L.verdict", "L.Entry", "L.report", "MS.select", "MS.Name", "DCS.plan"} <= {
        f"{m.group(1)}.{m.group(2)}" for m in re.finditer(r"\b(\w+)\.(\w+)[{(]", plan)
    }
    assert _misapplied(plan, _models()) == set()


def test_a_model_signature_the_renderer_misses_is_named() -> None:
    models = _models()
    planted = {
        **models,
        "L": models["L"].replace("on: Bool}", "on: Bool, extra: U32}"),
        "S": models["S"].replace(
            "def select(sc: +Maybe<U32>,", "def select(x: U32, sc: +Maybe<U32>,"
        ),
    }
    assert planted["L"] != models["L"] and planted["S"] != models["S"]
    assert _misapplied(_plan_with_every_input(), planted) == {"L.Entry", "S.select"}

"""The audit's region verdict on the k-space filling cohort decides as the proven Bend model does.

``construct/calibration_region`` models ``audit``: refused when either ERROR witness refuses
(``cohort_region_defect`` through ``cohort_maps_read_rung_measurable_bins``, or
``calibration_admission`` through ``coil_maps_calibrate_inside_the_core``), otherwise the
admission. The cohort fact is read by ``is_kspace_filling_cohort`` (the arm's declared
``workflow.cohort``; neither the model type nor the dataset decides it); the admission's facts are
the ones ``test_bend_calibration_region`` already binds. Cases run over a finite space, the
two witnesses end to end on planted documents, and live k-space arms.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest
import test_bend_calibration_region as base
from test_bend_calibration_region import PASSED, REFUSED

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics import calibration_core as cc
from spectramr.infrastructure.physics import rung_measurable_calibration as rmc
from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

pytestmark = pytest.mark.formal

KCD = "kspace_cold_diffusion"
#: The registered alias of the same generator: it takes coil maps, but the load-time rule
#: accepts a declared cohort on exactly ``kspace_cold_diffusion``.
ALIAS = "kspace_cold_diffusion_generator"
#: (dataset_type, model_type, declares workflow.cohort). The cohort is the declaration alone:
#: a ``kspace_cold_diffusion`` arm that does not declare it is off the cohort on every dataset
#: (the arms the retired model-type rule wrongly caught); `unet` takes no coil maps.
ARMS = (
    ("m4raw", KCD, True), ("fastmri", KCD, True), ("kspace", KCD, True), ("nifti_paired", KCD, True),
    ("m4raw", KCD, False), ("fastmri", KCD, False), ("kspace", KCD, False),
    ("nifti_paired", KCD, False),
    ("m4raw", "unet", False), ("fastmri", "unet", False), ("m4raw", ALIAS, False),
)  # fmt: skip
REGIONS = (None, "full_input_acs", "guaranteed_core", "core")
ACS = (4, 5, 24)
Case = tuple[bool, base.Case]


def _doc(dataset: str | None, model: str, region: Any, declared: bool = False) -> dict:
    est = {} if region is None else {"calibration_region": region}
    doc = {
        "data": {"dataset_type": dataset},
        "model": {"model_type": model},
        "physics": {"coil_processing": {"estimation": est}},
    }
    if declared:
        doc["workflow"] = {"cohort": "kspace_filling"}
    return doc


def _cohort_refuses(config: Any) -> bool:
    """The cohort witness's decision; its ConfigurationError on an unknown region refuses."""
    try:
        return rmc.cohort_region_defect(config) is not None
    except ConfigurationError:
        return True


def _audit(refuses: bool, admission: str) -> str:
    return REFUSED if refuses else admission


def _finite() -> list[tuple[dict, Case]]:
    from spectramr.models.diffusion.reverse_path import takes_coil_maps

    out = []
    space = itertools.product(ARMS, REGIONS, ("power_iter", "rss"), ACS, base.READINGS)
    for (dataset, model, declared), region, method, acs, core in space:
        doc = _doc(dataset, model, region, declared)
        case = (takes_coil_maps(model), region, method, acs, core)
        out.append((doc, (is_kspace_filling_cohort(doc), case)))
    return out


def _python(doc: dict, case: Case) -> str:
    return _audit(_cohort_refuses(doc), base._python(case[1]))


def _route(case: Case) -> str:
    cohort, inner = case
    return ("cohort_" if cohort else "") + base._route(inner)


def _bend_expr(case: Case) -> str:
    cohort, inner = case
    flag = "True{}" if cohort else "False{}"
    return base._bend_case(inner).replace("out(M.admission(", f"out(M.audit({flag}, ", 1)


def _planted() -> dict[str, dict]:
    """The admission's planted documents (C0 declares the cohort), each also with the declaration removed."""
    docs = {}
    for name, doc in base._planted().items():
        docs[name] = doc
        if (doc.get("workflow") or {}).get("cohort"):
            undeclared = {k: v for k, v in doc["workflow"].items() if k != "cohort"}
            docs[f"{name}_off_cohort"] = {**doc, "workflow": undeclared}
    return docs


@pytest.fixture(scope="module")
def e2e() -> list[tuple[str, Case, str]]:
    from spectramr.infrastructure.validation.witness.checks import cohort_calibration_checks
    from spectramr.infrastructure.validation.witness.checks.calibration_core_checks import (
        calibration_core_defects,
    )
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject

    def witness_refuses(doc: dict) -> bool:
        subject = WitnessSubject.for_ci("arm.yaml", doc)
        try:
            return not cohort_calibration_checks.cohort_maps_read_rung_measurable_bins(
                subject
            ).passed
        except ConfigurationError:
            return True

    rows = []
    for name, doc in _planted().items():
        refused = witness_refuses(doc) or bool(calibration_core_defects(doc))
        rows.append(
            (
                name,
                (is_kspace_filling_cohort(doc), base._facts_of(doc)),
                REFUSED if refused else PASSED,
            )
        )
    return rows


@pytest.fixture(scope="module")
def live() -> list[tuple[str, Case, str]]:
    from spectramr.config.overrides import apply_overrides
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts.calibration import calibration_fact

    rows = []
    for arm in [*base._live_arms(), "SCREEN"]:
        try:
            settings = TrainingSettings.from_yaml(base.REPO / (base.C0 if arm == "SCREEN" else arm))
        except Exception:  # an unloadable arm builds nothing; the audit owns it
            continue
        if arm == "SCREEN":
            settings = apply_overrides(settings, list(base.SCREEN))
        cohort, fact = is_kspace_filling_cohort(settings), calibration_fact(settings)
        assert fact is not None or not cohort, f"{arm}: a cohort arm that takes no coil maps"
        if fact is None or fact.outcome is None:
            continue
        core = fact.core or cc.CoreReading("no_ladder")  # not read: the outcome cannot depend on it
        case = (True, fact.region, fact.method, fact.acs_size, core)
        rows.append((arm, (cohort, case), _audit(_cohort_refuses(settings), fact.outcome)))
    return rows


@pytest.fixture(scope="module")
def bend_side(e2e, live, run_bend, tmp_path_factory) -> list[str]:
    cases = [c for _, c in _finite()] + [c for _, c, _ in e2e] + [c for _, c, _ in live]
    work = tmp_path_factory.mktemp("calibration_cohort")
    return base._bend_outcomes(cases, run_bend, work, expr=_bend_expr)


def test_every_cohort_arm_takes_coil_maps() -> None:
    from spectramr.models.diffusion.reverse_path import takes_coil_maps

    cohort = [doc for doc, (c, _) in _finite() if c]
    assert cohort and all(takes_coil_maps(d["model"]["model_type"]) for d in cohort)


def test_the_cohort_is_the_declaration_alone() -> None:
    """Declared is a member whatever the dataset; undeclared is not, whatever the model or dataset."""
    for dataset in ("m4raw", "fastmri", "kspace", "nifti_paired", None):
        for model in (KCD, "unet", ALIAS):
            assert is_kspace_filling_cohort(_doc(dataset, model, None, declared=True))
            assert not is_kspace_filling_cohort(_doc(dataset, model, None, declared=False))
    for undeclared in ({"workflow": {}}, {"workflow": {"cohort": "other"}}, {"workflow": None}):
        assert not is_kspace_filling_cohort({**_doc("m4raw", KCD, None), **undeclared})


@pytest.mark.parametrize("dataset", ["m4raw", "kspace", "nifti_paired"])
def test_an_undeclared_cold_diffusion_arm_is_never_refused_by_the_cohort_rule(dataset) -> None:
    """The arms the retired model-type rule caught: off the cohort, so any region passes this rule."""
    for region in (None, "full_input_acs", "guaranteed_core"):
        assert not _cohort_refuses(_doc(dataset, KCD, region))
    assert _cohort_refuses(_doc(dataset, KCD, "full_input_acs", declared=True))


def _load_alias_arm(tmp_path, cohort: bool):
    import yaml

    from spectramr.config.settings import TrainingSettings

    doc = yaml.safe_load((base.REPO / base.C0).read_text())
    doc["model"]["model_type"] = ALIAS
    doc["workflow"].pop("cohort", None)
    if cohort:
        doc["workflow"]["cohort"] = "kspace_filling"
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(doc))
    return TrainingSettings.from_yaml(path)


def test_the_alias_joins_by_declaring_and_the_load_refuses_that_declaration(tmp_path) -> None:
    """The registered alias takes coil maps; it is no longer outside the cohort by naming.

    The raw-dict predicate reads the declaration alone, so a document declaring the cohort on the
    alias is a member, and ``TrainingSettings`` refuses to load it: no loaded arm is a member on a
    model type other than ``kspace_cold_diffusion``. Undeclared, the alias is off the cohort.
    """
    assert is_kspace_filling_cohort(_doc("m4raw", ALIAS, "full_input_acs", declared=True))
    with pytest.raises(ValueError, match=r"workflow\.cohort: kspace_filling"):
        _load_alias_arm(tmp_path, cohort=True)
    loaded = _load_alias_arm(tmp_path, cohort=False)
    assert not is_kspace_filling_cohort(loaded)
    assert rmc.cohort_region_defect(loaded) is None


def test_python_matches_the_proven_model(e2e, live, bend_side) -> None:
    finite = _finite()
    python = [_python(d, c) for d, c in finite] + [p for *_, p in e2e] + [p for *_, p in live]
    n, m = len(finite), len(finite) + len(e2e)
    bend = bend_side[:n] + [b if b == REFUSED else PASSED for b in bend_side[n:m]] + bend_side[m:]
    cases = [c for _, c in finite] + [c for _, c, _ in e2e] + [c for _, c, _ in live]
    bad = [(c, p, b) for c, p, b in zip(cases, python, bend, strict=True) if p != b]
    assert not bad, bad[:5]


def test_cases_cover_every_route(e2e, live) -> None:
    cohort_routes = {f"cohort_{r}" for r in base.ROUTES - {"no_maps"}}
    assert {_route(c) for _, c in _finite()} == base.ROUTES | cohort_routes
    planted = {_route(c) for _, c, _ in e2e}
    assert planted >= {"cohort_undeclared", "cohort_full_input", "cohort_unknown", "cohort_fits",
                       "undeclared", "full_input", "fits", "too_wide", "cohort_too_wide"}  # fmt: skip
    assert {p for *_, p in e2e} == {REFUSED, PASSED}
    by_route = {(_route(c), p) for _, c, p in live}
    assert ("cohort_full_input", REFUSED) in by_route  # the SCREEN override at least
    assert ("cohort_fits", base.ADMITTED) in by_route
    assert any(not cohort for _, (cohort, _), _ in live)  # a live arm that does not declare it


def _defect_on(region: Any, cohort: bool):
    """A mutant of cohort_region_defect that flips its answer on one region, on or off the cohort."""
    real = rmc.cohort_region_defect

    def defect(config: Any) -> str | None:
        if (
            is_kspace_filling_cohort(config) == cohort
            and cc.declared_calibration_region(config) == region
        ):
            return None if real(config) else "mutant refusal"
        return real(config)

    return defect


def _dataset_decides(config: Any) -> bool:
    data = config.get("data") if isinstance(config, dict) else getattr(config, "data", None)
    kind = (
        data.get("dataset_type") if isinstance(data, dict) else getattr(data, "dataset_type", None)
    )
    return str(getattr(kind, "value", kind)) == "m4raw"


def _model_type_decides(config: Any) -> bool:
    """The retired rule: membership from the model type alone."""
    model = config.get("model") if isinstance(config, dict) else getattr(config, "model", None)
    kind = (
        model.get("model_type") if isinstance(model, dict) else getattr(model, "model_type", None)
    )
    return str(getattr(kind, "value", kind)) == KCD


# One Python mutant per cohort route, each keeping every other, and one per cohort fact.
_MUTANTS = {
    "cohort_undeclared_passes": ("cohort_region_defect", _defect_on(None, True)),
    "cohort_full_input_passes": ("cohort_region_defect", _defect_on("full_input_acs", True)),
    "cohort_refuses_core": ("cohort_region_defect", _defect_on("guaranteed_core", True)),
    "off_cohort_full_input_refused": ("cohort_region_defect", _defect_on("full_input_acs", False)),
    "off_cohort_undeclared_refused": ("cohort_region_defect", _defect_on(None, False)),
    "cohort_never_detected": ("is_kspace_filling_cohort", lambda c: False),
    "cohort_on_dataset_only": ("is_kspace_filling_cohort", _dataset_decides),
    "cohort_on_model_type_only": ("is_kspace_filling_cohort", _model_type_decides),
    "cohort_region_is_full_input": ("COHORT_REGION", "full_input_acs"),
    "undeclared_read_as_core": (
        "calibration_region",
        lambda c: str(cc.declared_calibration_region(c) or "guaranteed_core"),
    ),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side, monkeypatch) -> None:
    monkeypatch.setattr(rmc, *_MUTANTS[name])
    finite = _finite()
    assert [_python(d, c) for d, c in finite] != bend_side[: len(finite)], name

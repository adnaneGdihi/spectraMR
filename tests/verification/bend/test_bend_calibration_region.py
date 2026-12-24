"""The audit's calibration admission decides as the proven Bend model does.

One law set (``verification/bend/construct/calibration_region``) proves
``calibration_admission``. Here the same facts go through it over a finite space that
holds every route, through the audit witness end to end on planted documents (facts read
by the production readers), and through live k-space arms via the PLAN fact extractor.
"""

from __future__ import annotations

import copy
import itertools
import random
from pathlib import Path
from typing import Any

import pytest
import yaml
from bend_toolchain import BEND_ROOT, REPO, bend_bool, cases_program, run_cases

from spectramr.infrastructure.physics import calibration_core as cc
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "construct" / "calibration_region"
ADMITTED, NOT_CHECKED, REFUSED, PASSED = "admitted", "not_checked", "refused", "passed"
#: Stated here rather than read from BOX_METHODS, so a wrong production entry cannot move
#: the cases and the decision together.
BOX = frozenset({"power_iter", "espirit"})
KS = "experiments/inprogress/kspace_filling"
C0 = f"{KS}/relaunch_c0/experiment_11_c0.yaml"
NAMED_ARMS = (
    C0,
    f"{KS}/relaunch_c0/experiment_11_c0_mask_random.yaml",
    f"{KS}/relaunch_c0/experiment_11_c0_attn_bridge_only.yaml",
    f"{KS}/coil_agnostic/experiment_11_c0_coil_agnostic.yaml",
)
#: The relaunch screen's campaign overrides (kspace_filling_m4raw_relaunch_screen.yaml).
SCREEN = (
    "physics.coil_processing.estimation.calibration_region=full_input_acs",
    "physics.coil_processing.estimation.acs_size=24",
    "physics.coil_processing.estimation.kernel_size=12",
)
#: A k-space cold-diffusion arm whose forward process is Rician noise: no mask ladder.
RICIAN = "experiments/inprogress/pillars/exp_pillar_02_rician_cold_diffusion.yaml"
LIVE_SAMPLE = 40
ROUTES = {
    "no_maps", "undeclared", "full_input", "unknown", "boxless",
    "no_ladder", "unbuildable", "no_core", "no_axis", "fits", "too_wide",
}  # fmt: skip

Case = tuple[bool, Any, str, int, cc.CoreReading]


def _kept(h: int, w: int, side: int) -> cc.CoreReading:
    return cc.CoreReading("kept", height=h, width=w, side=side)


READINGS = (
    _kept(256, 256, 5), _kept(320, 320, 7), _kept(256, 256, 0), _kept(4, 256, 4),
    _kept(256, 3, 3), cc.CoreReading("no_ladder"), cc.CoreReading("unbuildable", "u"),
    cc.CoreReading("no_core", "c"), cc.CoreReading("no_axis", "a"),
)  # fmt: skip


def _route(case: Case) -> str:
    maps, region, method, acs, core = case
    if not maps:
        return "no_maps"
    named = {None: "undeclared", "full_input_acs": "full_input", "guaranteed_core": None}
    if (route := named.get(region, "unknown")) is not None:
        return route
    if method not in BOX:
        return "boxless"
    if core.status != "kept":
        return core.status
    wide = min(acs, core.height) > core.side or min(acs, core.width) > core.side
    return "too_wide" if wide else "fits"


def _python(case: Case) -> str:
    """The decision, read from the module so a monkeypatched mutant is what runs."""
    maps, region, method, acs, core = case
    return cc.calibration_admission(maps, region, lambda: (method, acs), lambda: core).outcome


def _finite() -> list[Case]:
    regions = (None, "full_input_acs", "guaranteed_core", "core")
    space = itertools.product(regions, ("power_iter", "espirit", "rss"), (1, 4, 5, 6, 24, 300))
    out = [(True, r, m, a, c) for (r, m, a), c in itertools.product(space, READINGS)]
    return out + [(False, r, "power_iter", 24, READINGS[0]) for r in regions]


def _bend_case(case: Case) -> str:
    maps, region, method, acs, core = case
    r = {None: "Undeclared", "full_input_acs": "FullInput", "guaranteed_core": "GuaranteedCore"}
    ladder = {"no_ladder": "NoLadder", "unbuildable": "Unbuildable", "no_core": "NoCore"}
    lad = ladder.get(core.status, "NoAxis") + "{}"
    if core.status == "kept":
        lad = f"Kept{{{core.height}, {core.width}, {core.side}}}"
    return (
        f"out(M.admission({bend_bool(maps)}, M.{r.get(region, 'OtherRegion')}{{}}, "
        f"{bend_bool(method in BOX)}, {acs}, M.{lad}))"
    )


def _bend_outcomes(cases: list, run_bend, work: Path, expr=_bend_case) -> list[str]:
    defs = (
        "def out(r: M.Out) -> U32:\n  match r:\n    case M.Admitted{}:\n      0\n"
        "    case M.NotChecked{}:\n      1\n    case M.Refused{}:\n      2\n"
    )
    text = cases_program(map(expr, cases), defs=defs)
    raw = run_cases(run_bend, work, text, model=LAW_DIR / "model.bend")
    return [(ADMITTED, NOT_CHECKED, REFUSED)[r] for r in raw]


def _est(doc: dict) -> dict:
    return doc["physics"]["coil_processing"]["estimation"]


def _planted() -> dict[str, dict]:
    """Raw documents, one per route at least, for the witness end to end (CI path)."""
    c0 = yaml.safe_load((REPO / C0).read_text())
    rician = yaml.safe_load((REPO / RICIAN).read_text())
    docs: dict[str, dict] = {}

    def plant(name: str, base: dict, est: dict, edit=lambda d: None) -> None:
        doc = copy.deepcopy(base)
        doc.setdefault("physics", {}).setdefault("coil_processing", {}).setdefault("estimation", {})
        _est(doc).update(est)
        edit(doc)
        docs[name] = doc

    core = {"calibration_region": "guaranteed_core", "method": "power_iter"}
    for acs in (4, 5, 6, 24):
        plant(f"core_acs{acs}", c0, {**core, "acs_size": acs})
    plant("espirit24", c0, {**core, "method": "espirit", "acs_size": 24})
    plant("rss", c0, {**core, "method": "rss"})
    plant("full24", c0, {"calibration_region": "full_input_acs", "acs_size": 24})
    plant("undeclared24", c0, {"acs_size": 24}, lambda d: _est(d).pop("calibration_region"))
    plant("unknown", c0, {"calibration_region": "core"})
    plant("no_maps", c0, {**core, "acs_size": 24}, lambda d: d["model"].update(model_type="unet"))
    # variable_density declares its disc core only under a min_center_fraction floor.
    plant("vd", c0, {**core, "acs_size": 5},
          lambda d: (d["undersampling"].update(acceleration_type="variable_density"),
                     d["undersampling"].pop("min_center_fraction", None)))  # fmt: skip
    plant("no_acq", c0, {**core, "acs_size": 5}, lambda d: d["data"].pop("acquisition"))
    plant("no_axis", c0, {**core, "acs_size": 5},
          lambda d: d["undersampling"].update(mask_direction=None))  # fmt: skip
    plant("no_ladder", rician, {**core, "acs_size": 24})
    return docs


def _facts_of(doc: dict, settings: Any = None) -> Case:
    """The decision's facts, each read by the production reader the audit uses."""
    from spectramr.infrastructure.validation.witness.checks.calibration_core_checks import (
        read_guaranteed_core,
    )
    from spectramr.models.diffusion.reverse_path import takes_coil_maps

    method, acs = cc.effective_estimation(doc)[:2]
    return (
        takes_coil_maps((doc.get("model") or {}).get("model_type")),
        cc.declared_calibration_region(doc),
        method,
        acs,
        read_guaranteed_core(doc, settings),
    )


@pytest.fixture(scope="module")
def e2e() -> list[tuple[str, Case, str]]:
    from spectramr.infrastructure.validation.witness.checks.calibration_core_checks import (
        calibration_core_defects,
    )

    return [
        (name, _facts_of(doc), REFUSED if calibration_core_defects(doc) else PASSED)
        for name, doc in _planted().items()
    ]


def _live_arms() -> list[str]:
    arms = sorted(
        str(p.relative_to(REPO))
        for p in tracked_yamls(REPO / "experiments" / "inprogress")
        if "kspace_cold_diffusion" in p.read_text(errors="ignore")
    )
    return sorted({*random.Random(0).sample(arms, min(LIVE_SAMPLE, len(arms))), *NAMED_ARMS})


@pytest.fixture(scope="module")
def live() -> list[tuple[str, Case, str]]:
    from spectramr.config.overrides import apply_overrides
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts.calibration import calibration_fact

    rows = []
    for arm in [*_live_arms(), "SCREEN"]:
        try:
            settings = TrainingSettings.from_yaml(REPO / (C0 if arm == "SCREEN" else arm))
        except Exception:  # an unloadable arm builds nothing; the audit owns it
            continue
        if arm == "SCREEN":
            settings = apply_overrides(settings, list(SCREEN))
        fact = calibration_fact(settings)
        if fact is None or fact.outcome is None:
            continue
        core = fact.core or cc.CoreReading("no_ladder")  # not read: the outcome cannot depend on it
        rows.append((arm, (True, fact.region, fact.method, fact.acs_size, core), fact.outcome))
    return rows


@pytest.fixture(scope="module")
def cases(e2e, live) -> list[Case]:
    return _finite() + [c for _, c, _ in e2e] + [c for _, c, _ in live]


@pytest.fixture(scope="module")
def bend_side(cases, run_bend, tmp_path_factory) -> list[str]:
    return _bend_outcomes(cases, run_bend, tmp_path_factory.mktemp("calibration"))


def test_python_matches_the_proven_model(cases, e2e, live, bend_side) -> None:
    finite = _finite()
    python = [_python(c) for c in finite]
    python += [p for *_, p in e2e] + [p for *_, p in live]
    bend = bend_side[: len(finite)]
    bend += [b if b == REFUSED else PASSED for b in bend_side[len(finite) : len(finite) + len(e2e)]]
    bend += bend_side[len(finite) + len(e2e) :]
    bad = [(c, p, b) for c, p, b in zip(cases, python, bend, strict=True) if p != b]
    assert not bad, bad[:5]


def test_cases_cover_every_route(e2e, live) -> None:
    assert {_route(c) for c in _finite()} == ROUTES
    assert {_route(c) for _, c, _ in e2e} == ROUTES
    assert {p for *_, p in e2e} == {REFUSED, PASSED}
    assert {_route(c) for _, c, _ in live} >= {"fits", "full_input"}
    assert len({a for a, *_ in live}) >= 20 and "SCREEN" in {a for a, *_ in live}


def _flip(route: str, outcome: str):
    """A mutant of the decision that answers ``outcome`` on ``route`` and keeps every other."""
    real = cc.calibration_admission

    def admission(maps, region, estimation, read_core):
        case = (maps, region, *estimation(), read_core())
        if _route(case) == route:
            return cc.CalibrationAdmission(outcome)
        return real(maps, region, estimation, read_core)

    return admission


def _wide_on_h_only(method, acs_size, h, w, side):
    return "too wide" if min(acs_size, h) > side else None


def _equal_is_wide(method, acs_size, h, w, side):
    return "too wide" if min(acs_size, h) >= side or min(acs_size, w) >= side else None


_FLIPS = (
    ("no_maps", REFUSED), ("undeclared", REFUSED), ("full_input", REFUSED),
    ("unknown", NOT_CHECKED), ("boxless", ADMITTED), ("no_ladder", ADMITTED),
    ("unbuildable", NOT_CHECKED), ("no_core", ADMITTED), ("no_axis", ADMITTED),
    ("fits", REFUSED), ("too_wide", ADMITTED),
)  # fmt: skip
# One Python mutant per route of calibration_admission, each keeping every other route,
# and one per production fact the box comparison reads.
_MUTANTS = {
    **{f"{r}_{o}": ("calibration_admission", _flip(r, o)) for r, o in _FLIPS},
    "width_ignored": ("box_defect", _wide_on_h_only),
    "equal_box_refused": ("box_defect", _equal_is_wide),
    "espirit_not_a_box": ("BOX_METHODS", ("power_iter",)),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side, monkeypatch) -> None:
    monkeypatch.setattr(cc, *_MUTANTS[name])
    finite = _finite()
    assert [_python(c) for c in finite] != bend_side[: len(finite)], name


def _plane(n: int, cols: slice) -> Any:
    import torch

    plane = torch.zeros(1, 1, n, n)
    plane[..., cols] = 1.0
    return plane


@pytest.mark.parametrize(
    "plane", [_plane(32, slice(0, 0)), _plane(32, slice(0, 5))], ids=["empty", "off_centre"]
)
def test_a_core_without_the_centre_bin_reads_side_zero_and_refuses_every_box(plane) -> None:
    """The production reader's route to the model's ``Kept{h, w, 0}``: no box fits, not even 1."""
    from types import SimpleNamespace

    process = SimpleNamespace(guaranteed_core_plane=lambda *_a: plane)
    reading, _ = cc.read_core(process, (32, 32), "cpu")
    assert reading == _kept(32, 32, 0)
    assert _python((True, "guaranteed_core", "power_iter", 1, reading)) == REFUSED


def test_a_core_status_outside_the_models_ladder_raises_rather_than_refusing() -> None:
    """The model's ladder type is closed; Python's status is a string, so it closes it by raising."""
    stray = cc.CoreReading("kept_ish", "a reader that grew a status")
    with pytest.raises(ValueError, match="unknown core status 'kept_ish'"):
        _python((True, "guaranteed_core", "power_iter", 5, stray))

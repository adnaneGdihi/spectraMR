"""The k-space filling cohort predicate, its metric refusal and its load-time rule match the proven model.

An arm is in the cohort only when it declares ``workflow.cohort: kspace_filling``; the model
type and the dataset never decide it. ``is_kspace_filling_cohort`` is run on a raw dict, an
attribute tree with plain leaves and one with enum leaves, over every declaration state each
form can carry (the cohort's value, another value or near miss, a workflow block with no key,
no workflow block), every class of model type and every class of dataset.
``cohort_metric_refusal`` is run on the two attribute forms over every declaration class of
``metrics.compute``, the legacy flag and ``validation.scoring.compute``. The load-time rule is
run through the production validator ``TrainingSettings._declared_cohort_needs_its_model``
(called directly on a stand-in carrying ``workflow`` and ``model``, as it is a plain function)
and through ``WorkflowConfigSchema`` for an unknown value; two real ``TrainingSettings``
loads confirm the same path. Python decides each case through the production functions; Bend
sees only the classes. The classes come from the documented contract and are checked against
the live tables, and a corpus test runs the raw-dict predicate over every experiment YAML.
"""

from __future__ import annotations

import enum
import inspect
import itertools
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from bend_toolchain import (
    BEND_ROOT,
    REPO,
    assert_agrees,
    assert_covers,
    bend_bool,
    cases_program,
    plant,
)

from spectramr.config.schemas.enums import Cohort
from spectramr.config.schemas.workflow import WorkflowConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.core.metrics import retired_names
from spectramr.infrastructure.training.strategies.mixins import validation_metric_set as vms
from spectramr.infrastructure.validation import cohort_scope

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "cohort_scope" / "model.bend"

ABSENT_LEAF, NONE_LEAF, ABSENT_PARENT = (object(), object(), object())
_MISSING = [ABSENT_LEAF, NONE_LEAF, ABSENT_PARENT]
ABSENT = object()

DECLARED = "kspace_filling"
COHORT_PATH = "workflow.cohort"
MODEL_PATH = "model.model_type"
DATASET_PATH = "data.dataset_type"
OWN_MODEL = "kspace_cold_diffusion"
_REGIME = "mri_structural"
#: The classes of the model type and the dataset only show that no value of either matters
#: ("Exact" of the dataset is the one the old rule required).
DS = {
    "Exact": ["m4raw"],
    "Near": ["M4Raw", "m4raw_v2"],
    "Other": ["kspace", "nifti_paired", "fastmri", 4],
    "Missing": _MISSING,
}
MT = {
    "Exact": [OWN_MODEL],
    "Near": ["kspace_cold_diffusion_generator", "kspace", "KSpace_Cold_Diffusion"],
    "Other": ["unet", "", True],
    "Missing": _MISSING,
}
#: What a raw dict or a plain attribute tree can hold in ``workflow.cohort`` besides the value.
WRONG = [
    "Kspace_Filling",
    "KSPACE_FILLING",
    "kspace_filling ",
    " kspace_filling",
    "kspace",
    "kspace_filling_v2",
    "kspace-filling",
    OWN_MODEL,
    "",
    4,
    True,
]
#: The retired names (lower case) the contract names; a name matches whatever its case.
RETIRED = {"kspace_error", "kspaceerror"}
COMPUTE = {
    "CNone": [ABSENT_PARENT, ABSENT_LEAF, NONE_LEAF, []],
    "CRetired": [
        ["kspace_error"],
        ["psnr", "KSpace_Error"],
        ["KSPACEERROR"],
        ["kspaceerror", "ssim"],
    ],
    "CClean": [
        ["psnr"],
        ["ssim", "kspace_error_combined", "kspace_error_per_coil"],
        ["kspace_errors"],
    ],
}
SCORING = {
    "SNone": [ABSENT_PARENT, ABSENT_LEAF, NONE_LEAF, [], {}],
    "SRetired": [["kspace_error"], ["SSIM", "KSpace_Error"], {"kspace_error": True},
                 {"KSPACEERROR": 1, "psnr": False}],
    "SOff": [{"kspace_error": False}, {"kspace_error": 0, "psnr": True}, {"kspaceerror": None}],
    "SClean": [["ssim"], {"ssim": True, "kspace_error_combined": True},
               ["kspace_error_per_coil"], {"psnr": True}],
}  # fmt: skip
FORMS = ["AsDict", "AsObject", "AsEnum"]
OBJECT_FORMS = FORMS[1:]
CLASSES = ["Exact", "Near", "Other", "Missing"]
DECLS = ["Declared", "Wrong", "NoKey", "NoBlock"]


def _carries(form: str, decl: str) -> bool:
    """A settings object (enum leaves) cannot hold a wrong value: the enum refuses it at load."""
    return not (form == "AsEnum" and decl == "Wrong")


def _enum_leaf(raw: object) -> object:
    return enum.Enum("Leaf", {"v": raw}).v if isinstance(raw, (str, int)) else raw


def _block(form: str, **leaves: object) -> object:
    return dict(leaves) if form == "AsDict" else SimpleNamespace(**leaves)


def _workflow(form: str, decl: str) -> list[object]:
    """Every way ``form`` can carry the declaration state ``decl`` in ``workflow``."""
    if form == "AsEnum":
        real = WorkflowConfigSchema
        return {
            "Declared": [
                SimpleNamespace(cohort=_enum_leaf(DECLARED)),
                real(regime=_REGIME, cohort=Cohort.KSPACE_FILLING),
            ],
            "NoKey": [real(regime=_REGIME), SimpleNamespace(cohort=None)],
        }.get(decl, [ABSENT, None])
    return {
        "Declared": [_block(form, regime=_REGIME, cohort=DECLARED)],
        "Wrong": [_block(form, cohort=v) for v in WRONG],
        "NoKey": [_block(form, regime=_REGIME), _block(form, cohort=None), _block(form)],
        "NoBlock": [ABSENT, None],
    }[decl]


def _set(tree: dict, top: str, path: tuple[str, ...], value: object) -> None:
    if value is ABSENT_PARENT:
        tree.pop(top, None)
    elif value is not ABSENT_LEAF:
        node = tree[top]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = None if value is NONE_LEAF else value


def _config(form, wf, ds, mt, compute=ABSENT_LEAF, legacy=False, scoring=ABSENT_LEAF):
    if form == "AsEnum":
        ds, mt = (v if v in _MISSING else _enum_leaf(v) for v in (ds, mt))
    tree: dict = {"data": {}, "model": {}, "metrics": {}, "validation": {"scoring": {}}}
    tree["metrics"]["compute_kspace_error"] = legacy
    _set(tree, "data", ("dataset_type",), ds)
    _set(tree, "model", ("model_type",), mt)
    _set(tree, "metrics", ("compute",), compute)
    _set(tree, "validation", ("scoring", "compute"), scoring)
    if form == "AsDict":
        return tree if wf is ABSENT else {**tree, "workflow": wf}
    ns = SimpleNamespace
    parts = {top: ns(**body) for top, body in tree.items() if top != "validation"}
    if "validation" in tree:
        parts["validation"] = ns(scoring=ns(**tree["validation"]["scoring"]))
    if wf is not ABSENT:
        parts["workflow"] = wf
    return ns(**parts)


def check_vocabulary(table: dict, values: list, retired: dict) -> None:
    """The cases' declared value, the one membership fact and the retired names are the live ones."""
    assert set(table) == {COHORT_PATH}, f"membership reads facts {sorted(table)}"
    assert table[COHORT_PATH] == DECLARED, table
    assert list(values) == [DECLARED], f"the Cohort enum holds {list(values)}"
    assert set(retired) == RETIRED, (
        f"retired names {sorted(retired)}, cases expect {sorted(RETIRED)}"
    )


def _live() -> tuple[dict, list, dict]:
    return (
        cohort_scope.KSPACE_FILLING_COHORT,
        [c.value for c in Cohort],
        retired_names.COHORT_RETIRED_METRICS,
    )


def test_the_case_vocabulary_is_the_live_one() -> None:
    check_vocabulary(*_live())


def test_a_second_cohort_fact_or_value_or_retired_name_turns_the_vocabulary_red() -> None:
    table, values, retired = _live()
    with pytest.raises(AssertionError, match=r"model\.model_type"):
        check_vocabulary({**table, MODEL_PATH: OWN_MODEL}, values, retired)
    with pytest.raises(AssertionError, match=r"data\.dataset_type"):
        check_vocabulary({**table, DATASET_PATH: "m4raw"}, values, retired)
    with pytest.raises(AssertionError, match="holds"):
        check_vocabulary(table, [*values, "second_cohort"], retired)
    with pytest.raises(AssertionError, match="new_metric"):
        check_vocabulary(table, values, {**retired, "new_metric": "x"})
    with pytest.raises(AssertionError):
        check_vocabulary({COHORT_PATH: "kspace"}, values, retired)


def test_the_old_rule_keyed_on_the_model_type_turns_the_vocabulary_red() -> None:
    with pytest.raises(AssertionError, match=r"model\.model_type"):
        check_vocabulary({MODEL_PATH: OWN_MODEL}, *_live()[1:])


# ---- membership ------------------------------------------------------------------------

MEMBER_KEYS = [
    (f, d, dc, mc)
    for f in FORMS
    for d in DECLS
    if _carries(f, d)
    for dc, mc in itertools.product(CLASSES, CLASSES)
]
MEMBER_CASES = [
    (key, wf, dv, mv)
    for key in MEMBER_KEYS
    for wf in _workflow(*key[:2])
    for dv, mv in itertools.product(DS[key[2]], MT[key[3]])
]


def _member_py(case, fn=cohort_scope.is_kspace_filling_cohort) -> int:
    (form, *_), wf, dv, mv = case
    return int(fn(_config(form, wf, dv, mv)))


_OUT = (
    "def out(b: Bool) -> U32:\n  match b:\n    case True{}:\n      1\n    case False{}:\n      0\n"
)
_CHUNK = 400


def _bend(bend_cases, name: str, calls: list[str]) -> list[int]:
    chunks = [cases_program(calls[i : i + _CHUNK], defs=_OUT) for i in range(0, len(calls), _CHUNK)]
    return bend_cases(name, chunks, model=MODEL)


@pytest.fixture(scope="module")
def member_classes(bend_cases) -> dict[tuple[str, str, str, str], int]:
    calls = [
        f"out(M.member(M.{f}{{}}, M.{d}{{}}, M.{s}{{}}, M.{x}{{}}))" for f, d, s, x in MEMBER_KEYS
    ]
    return dict(zip(MEMBER_KEYS, _bend(bend_cases, "cohort_member", calls), strict=True))


@pytest.fixture(scope="module")
def member_bend(member_classes) -> list[int]:
    return [member_classes[c[0]] for c in MEMBER_CASES]


def test_membership_matches_the_proven_model(member_bend) -> None:
    assert_agrees(MEMBER_CASES, _member_py, member_bend)


def test_membership_cases_cover_every_route_with_both_outcomes(member_classes) -> None:
    members = {k for k, v in member_classes.items() if v}
    assert members == {k for k in MEMBER_KEYS if k[1] == "Declared"}
    assert {(k[0], k[1]) for k in MEMBER_KEYS} == {
        (f, d) for f in FORMS for d in DECLS if _carries(f, d)
    }
    # Whatever the model type and the dataset say, the declaration decides.
    for f, d in {k[:2] for k in MEMBER_KEYS}:
        assert {member_classes[k] for k in MEMBER_KEYS if k[:2] == (f, d)} == {int(d == "Declared")}
    assert {c[0][1] for c in MEMBER_CASES} == set(DECLS)
    # Each way of missing a fact is run, for the declaration, the model type and the dataset.
    assert {c[1] for c in MEMBER_CASES if c[0][1] == "NoBlock"} == {ABSENT, None}
    for pos, cls_at in ((2, 2), (3, 3)):
        assert {c[pos] for c in MEMBER_CASES if c[0][cls_at] == "Missing"} == set(_MISSING)
    # The pairs the old rule got wrong: the cohort's model on another dataset, undeclared;
    # a declaration on another model type; the alias of the cohort's model type.
    assert any(c[3] == OWN_MODEL and c[0][1] == "NoKey" and c[2] == "fastmri" for c in MEMBER_CASES)
    assert any(c[3] == "unet" and c[0][1] == "Declared" for c in MEMBER_CASES)
    assert any(c[3] == "kspace_cold_diffusion_generator" for c in MEMBER_CASES)
    assert {c[2] for c in MEMBER_CASES} >= {"m4raw", "kspace", "nifti_paired"}
    assert {c[0][0] for c in MEMBER_CASES} == set(FORMS)


def _py_cohort(old: str, new: str):
    return plant(cohort_scope, old, new, "is_kspace_filling_cohort")


_ALL = (
    "    return all(_read(config, path) == value for path, value in KSPACE_FILLING_COHORT.items())"
)
_MT = f'_read(config, "{MODEL_PATH}")'
_DS = f'_read(config, "{DATASET_PATH}")'
_OLD = {COHORT_PATH: DECLARED, MODEL_PATH: OWN_MODEL}
_MEMBER_MUTANTS = {
    "old_rule_model_type_alone_decides": (_ALL, f'    return {_MT} == "{OWN_MODEL}"'),
    "model_type_is_also_required": (_ALL, f'{_ALL} and {_MT} == "{OWN_MODEL}"'),
    "model_type_alone_makes_a_member": (
        _ALL,
        f"    return any(_read(config, path) == value for path, value in {_OLD!r}.items())",
    ),
    "dataset_is_also_required": (_ALL, f'{_ALL} and {_DS} == "m4raw"'),
    "dataset_alone_makes_a_member": (_ALL, f'    return {_DS} == "m4raw"'),
    "declaration_dropped": (_ALL, "    return True"),
    "declaration_case_folded": (
        _ALL,
        _ALL.replace("_read(config, path) == value", "str(_read(config, path)).lower() == value"),
    ),
    "declaration_stripped": (
        _ALL,
        _ALL.replace("_read(config, path) == value", "str(_read(config, path)).strip() == value"),
    ),
    "declaration_by_prefix": (
        _ALL,
        _ALL.replace(
            "_read(config, path) == value", 'str(_read(config, path)).startswith("kspace")'
        ),
    ),
    "a_missing_key_counts": (_ALL, _ALL.replace("== value", "in (value, None)")),
    "enum_leaf_not_unwrapped": ('    return getattr(node, "value", node)', "    return node"),
    "dict_form_not_read": (
        "        node = node.get(key) if isinstance(node, dict) else getattr(node, key, None)",
        "        node = getattr(node, key, None)",
    ),
}


@pytest.mark.parametrize("name", sorted(_MEMBER_MUTANTS))
def test_planted_membership_mutation_is_caught(name: str, member_bend) -> None:
    mutant = _py_cohort(*_MEMBER_MUTANTS[name])
    got = [_member_py(c, fn=mutant) for c in MEMBER_CASES]
    assert got != member_bend


def test_the_unwrap_mutant_needs_a_plain_enum_leaf() -> None:
    """A real Cohort is a StrEnum and equals its value, so only a plain Enum leaf shows the unwrap."""
    assert Cohort.KSPACE_FILLING == DECLARED
    assert enum.Enum("Leaf", {"v": DECLARED}).v != DECLARED


def test_planted_table_that_gains_the_model_type_is_caught(member_bend, monkeypatch) -> None:
    """The table with a second fact (all of them required): a declared arm on another model fails."""
    monkeypatch.setitem(cohort_scope.KSPACE_FILLING_COHORT, MODEL_PATH, OWN_MODEL)
    assert [_member_py(c) for c in MEMBER_CASES] != member_bend


def test_planted_table_keyed_on_the_model_type_is_caught(member_bend, monkeypatch) -> None:
    """The old rule: the table holds the model type instead of the declaration."""
    monkeypatch.setattr(cohort_scope, "KSPACE_FILLING_COHORT", {MODEL_PATH: OWN_MODEL})
    assert [_member_py(c) for c in MEMBER_CASES] != member_bend


def test_planted_table_edit_of_the_declared_value_is_caught(member_bend, monkeypatch) -> None:
    monkeypatch.setitem(cohort_scope.KSPACE_FILLING_COHORT, COHORT_PATH, "other")
    assert [_member_py(c) for c in MEMBER_CASES] != member_bend


def test_all_to_any_is_only_safe_while_the_table_has_one_fact(member_bend) -> None:
    """``any`` over the one-fact table equals ``all`` (so the closure pins the table to one fact)."""
    anyfn = _py_cohort(_ALL, _ALL.replace("all(", "any("))
    assert [_member_py(c, fn=anyfn) for c in MEMBER_CASES] == member_bend
    assert len(cohort_scope.KSPACE_FILLING_COHORT) == 1


# ---- the retired-metric refusal --------------------------------------------------------

REFUSE_KEYS = [
    (f, d, dc, mc, cc, lg, sc)
    for f in OBJECT_FORMS
    for d in DECLS
    if _carries(f, d)
    for dc, mc in itertools.product(CLASSES, CLASSES)
    for cc, lg, sc in itertools.product(COMPUTE, (False, True), SCORING)
]


def _pick(table: dict, cls: str, i: int) -> object:
    values = table[cls]
    return values[i % len(values)]


def _refuse_cases() -> list[tuple]:
    out = []
    for key in REFUSE_KEYS:
        form, decl, dc, mc, cc, legacy, sc = key
        for i in range(4):
            compute = _pick(COMPUTE, cc, i)
            if compute is ABSENT_PARENT and legacy:  # no metrics block to carry the flag
                compute = ABSENT_LEAF
            wfs = _workflow(form, decl)
            out.append(
                (key, wfs[i % len(wfs)], _pick(DS, dc, i), _pick(MT, mc, i), compute,
                 _pick(SCORING, sc, i))
            )  # fmt: skip
    return out


REFUSE_CASES = _refuse_cases()


def _refuse_py(case, fn=vms.cohort_metric_refusal) -> int:
    (form, _, _, _, _, legacy, _), wf, dv, mv, compute, scoring = case
    return int(fn(_config(form, wf, dv, mv, compute, legacy, scoring)) is not None)


@pytest.fixture(scope="module")
def refuse_classes(bend_cases) -> dict[tuple, int]:
    calls = [
        f"out(M.refuses(M.{f}{{}}, M.{d}{{}}, M.{s}{{}}, M.{x}{{}}, M.{c}{{}}, {bend_bool(lg)}, "
        f"M.{k}{{}}))"
        for f, d, s, x, c, lg, k in REFUSE_KEYS
    ]
    return dict(zip(REFUSE_KEYS, _bend(bend_cases, "cohort_refuse", calls), strict=True))


@pytest.fixture(scope="module")
def refuse_bend(refuse_classes) -> list[int]:
    return [refuse_classes[c[0]] for c in REFUSE_CASES]


def test_refusal_matches_the_proven_model(refuse_bend) -> None:
    assert_agrees(REFUSE_CASES, _refuse_py, refuse_bend)


def test_refusal_cases_cover_every_route_with_both_outcomes(refuse_classes) -> None:
    assert_covers(refuse_classes.values(), {0, 1}, "outcome")
    member = [k for k in REFUSE_KEYS if k[1] == "Declared"]
    refused = {k[4:] for k in member if refuse_classes[k]}
    assert ("CRetired", False, "SNone") in refused and ("CClean", False, "SRetired") in refused
    assert ("CNone", True, "SNone") in refused  # the legacy flag, with metrics.compute empty
    kept = {k[4:] for k in member if not refuse_classes[k]}
    assert {
        ("CClean", True, "SOff"),
        ("CClean", True, "SNone"),
        ("CClean", False, "SClean"),
    } <= kept
    assert ("CNone", False, "SNone") in kept and ("CRetired", True, "SOff") not in kept
    # A declared retired metric outside the cohort is kept, whatever the model and dataset say.
    for k in REFUSE_KEYS:
        if k[1] != "Declared":
            assert not refuse_classes[k], k
    # Inside the cohort neither the model type nor the dataset changes the verdict.
    for k in member:
        same = {refuse_classes[(*k[:2], d, m, *k[4:])] for d in CLASSES for m in CLASSES}
        assert len(same) == 1, k
    # A declared arm on a non-cohort model, and the cohort's model without the declaration.
    assert any(c[3] == "unet" and c[0][1] == "Declared" for c in REFUSE_CASES)
    assert any(c[3] == OWN_MODEL and c[0][1] == "NoKey" for c in REFUSE_CASES)
    names = {n.lower() for c in COMPUTE["CRetired"] for n in c}
    assert names >= RETIRED, "the cases name every retired spelling in a mixed case"


def _plant_retired(monkeypatch, old: str, new: str, name: str = "retired_metric_refusal") -> None:
    monkeypatch.setattr(retired_names, name, plant(retired_names, old, new, name))


_DECL = '    scoring = getattr(getattr(config, "validation", None), "scoring", None)\n'
_GATE = "    return retired_metric_refusal(config) if is_kspace_filling_cohort(config) else None"
_REFUSE_MUTANTS = {
    "refusal_ignores_scoring": (_DECL, "    scoring = None\n"),
    "scoring_switched_off_counts": (
        "    names = [k for k, on in declared.items() if on] if isinstance(declared, dict)",
        "    names = [k for k, on in declared.items()] if isinstance(declared, dict)",
    ),
    "refusal_ignores_metrics_compute": (
        '    for name in getattr(metrics, "compute", None) or ():',
        "    for name in ():",
    ),
    "legacy_flag_ignored": (
        '    if not getattr(metrics, "compute", None) and getattr(metrics, "compute_kspace_error", False):',
        "    if False:",
    ),
    "legacy_flag_counts_with_a_compute_list": (
        '    if not getattr(metrics, "compute", None) and getattr(metrics, "compute_kspace_error", False):',
        '    if getattr(metrics, "compute_kspace_error", False):',
    ),
    "retired_names_case_sensitive": (
        "    return COHORT_RETIRED_METRICS.get(str(name).lower())",
        "    return COHORT_RETIRED_METRICS.get(str(name))",
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_REFUSE_MUTANTS))
def test_planted_refusal_mutation_is_caught(name: str, refuse_bend, monkeypatch) -> None:
    _plant_retired(monkeypatch, *_REFUSE_MUTANTS[name])
    assert [_refuse_py(c) for c in REFUSE_CASES] != refuse_bend


def _gated(condition: str):
    return plant(
        vms,
        _GATE,
        "    from spectramr.infrastructure.validation import cohort_scope\n"
        f"    return retired_metric_refusal(config) if {condition} else None",
        "cohort_metric_refusal",
    )


_IS_OWN = f'(cohort_scope._read(config, "{MODEL_PATH}") == "{OWN_MODEL}")'
_IS_M4RAW = f'(cohort_scope._read(config, "{DATASET_PATH}") == "m4raw")'
_IS_MEMBER = "cohort_scope.is_kspace_filling_cohort(config)"
_REFUSE_GATES = {
    "refusal_not_gated_on_membership": "True",
    "refusal_gated_on_the_model_type_only": _IS_OWN,
    "refusal_requires_the_model_type_too": f"({_IS_MEMBER} and {_IS_OWN})",
    "refusal_gated_on_the_dataset_only": _IS_M4RAW,
    "refusal_requires_the_dataset_too": f"({_IS_MEMBER} and {_IS_M4RAW})",
}


@pytest.mark.parametrize("name", sorted(_REFUSE_GATES))
def test_planted_refusal_gate_is_caught(name: str, refuse_bend) -> None:
    assert [_refuse_py(c, fn=_gated(_REFUSE_GATES[name])) for c in REFUSE_CASES] != refuse_bend


@pytest.mark.parametrize("dropped", sorted(RETIRED))
def test_planted_retired_name_dropped_from_the_table_is_caught(
    dropped: str, refuse_bend, monkeypatch
) -> None:
    kept = {k: v for k, v in retired_names.COHORT_RETIRED_METRICS.items() if k != dropped}
    monkeypatch.setattr(retired_names, "COHORT_RETIRED_METRICS", kept)
    assert [_refuse_py(c) for c in REFUSE_CASES] != refuse_bend
    with pytest.raises(AssertionError, match=dropped):
        check_vocabulary(*_live())


@pytest.mark.xfail(
    strict=True,
    reason=(
        "retired_metric_refusal reads attributes, so a raw YAML dict that is in the cohort "
        "and declares kspace_error is never refused; no production caller passes a dict "
        "(the three callers pass settings), so the law covers settings objects only."
    ),
)
def test_refusal_reads_a_raw_dict_like_an_object() -> None:
    wf = _workflow("AsDict", "Declared")[0]
    cfg = _config("AsDict", wf, "fastmri", OWN_MODEL, ["kspace_error"])
    obj_wf = _workflow("AsObject", "Declared")[0]
    obj = _config("AsObject", obj_wf, "fastmri", OWN_MODEL, ["kspace_error"])
    assert (vms.cohort_metric_refusal(cfg) is None) == (vms.cohort_metric_refusal(obj) is None)


# ---- the load-time rules ---------------------------------------------------------------

_DECORATORS = TrainingSettings.__pydantic_decorators__.model_validators
_VALIDATOR_NAME = "_declared_cohort_needs_its_model"
LOAD_CLASSES = ["Exact", "Near", "Other"]  # a loaded model always has a type
LOAD_KEYS = list(itertools.product(DECLS, LOAD_CLASSES))
_LOAD_WORKFLOW = {
    "Declared": [DECLARED],
    "Wrong": WRONG,
    "NoKey": [None],
    "NoBlock": [ABSENT],
}
LOAD_CASES = [
    (key, v, mv) for key in LOAD_KEYS for v in _LOAD_WORKFLOW[key[0]] for mv in MT[key[1]]
]


def check_validator_registered(decorators: dict) -> None:
    assert _VALIDATOR_NAME in decorators, f"{_VALIDATOR_NAME} is not a model validator any more"


def _validator():
    return _DECORATORS[_VALIDATOR_NAME].func


def _load_py(case, fn=None) -> int:
    """1 when the declaration is refused at load: by the Cohort enum or by the model validator."""
    fn = fn or _validator()
    _, value, model_type = case
    try:
        workflow = None if value is ABSENT else WorkflowConfigSchema(regime=_REGIME, cohort=value)
        fn(SimpleNamespace(workflow=workflow, model=SimpleNamespace(model_type=model_type)))
    except ValueError:  # pydantic's ValidationError is one, and the validator raises one
        return 1
    return 0


@pytest.fixture(scope="module")
def load_classes(bend_cases) -> dict[tuple[str, str], int]:
    calls = [f"out(M.load_refuses(M.{d}{{}}, M.{x}{{}}))" for d, x in LOAD_KEYS]
    return dict(zip(LOAD_KEYS, _bend(bend_cases, "cohort_load", calls), strict=True))


@pytest.fixture(scope="module")
def load_bend(load_classes) -> list[int]:
    return [load_classes[c[0]] for c in LOAD_CASES]


def test_the_validator_is_registered_on_the_settings() -> None:
    check_validator_registered(_DECORATORS)


def test_a_dropped_validator_turns_the_registration_red() -> None:
    with pytest.raises(AssertionError, match=_VALIDATOR_NAME):
        check_validator_registered({k: v for k, v in _DECORATORS.items() if k != _VALIDATOR_NAME})


def test_load_matches_the_proven_model(load_bend) -> None:
    assert_agrees(LOAD_CASES, _load_py, load_bend)


def test_load_cases_cover_every_route_with_both_outcomes(load_classes) -> None:
    assert load_classes == {
        (d, x): int(d == "Wrong" or (d == "Declared" and x != "Exact")) for d, x in LOAD_KEYS
    }
    assert {c[1] for c in LOAD_CASES if c[0][0] == "Declared"} == {DECLARED}
    assert {c[1] for c in LOAD_CASES if c[0][0] == "Wrong"} == set(WRONG)
    assert {c[2] for c in LOAD_CASES if c[0][0] == "NoKey"} >= {OWN_MODEL, "unet"}
    assert any(c[1] is ABSENT and c[2] == "unet" for c in LOAD_CASES)
    assert any(
        c[2] == "kspace_cold_diffusion_generator" and c[0][0] == "Declared" for c in LOAD_CASES
    )


def _plant_validator(old: str, new: str):
    src = textwrap.dedent(inspect.getsource(_validator()))
    src = src[src.index("def ") :]
    assert src.count(old) == 1, f"the mutant no longer applies once: {old!r}"
    space: dict = {}
    exec(compile(src.replace(old, new), "<planted validator>", "exec"), space)
    return space[_VALIDATOR_NAME]


_COND = f'if cohort is not None and self.model.model_type != "{OWN_MODEL}":'
_LOAD_MUTANTS = {
    "validator_dropped": (_COND, "if False:"),
    "validator_refuses_the_converse": (
        _COND,
        f'if self.model.model_type != "{OWN_MODEL}":\n'
        '        cohort = cohort or type("C", (), {"value": "none"})()',
    ),
    "validator_accepts_a_near_miss_model_type": (
        f'!= "{OWN_MODEL}"',
        f'not in ("{OWN_MODEL}", "kspace_cold_diffusion_generator")',
    ),
    "validator_inverted": (f'!= "{OWN_MODEL}"', f'== "{OWN_MODEL}"'),
}


@pytest.mark.parametrize("name", sorted(_LOAD_MUTANTS))
def test_planted_load_mutation_is_caught(name: str, load_bend) -> None:
    mutant = _plant_validator(*_LOAD_MUTANTS[name])
    assert [_load_py(c, fn=mutant) for c in LOAD_CASES] != load_bend


def test_planted_validator_that_returns_self_is_caught(load_bend) -> None:
    assert [_load_py(c, fn=lambda self: self) for c in LOAD_CASES] != load_bend


_ARM = "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml"


def _load(tmp_path: Path, *, cohort=None, model_type=None) -> TrainingSettings:
    doc = yaml.safe_load((REPO / _ARM).read_text())
    doc["workflow"].pop("cohort", None)
    if cohort is not None:
        doc["workflow"]["cohort"] = cohort
    if model_type is not None:
        doc["model"]["model_type"] = model_type
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(doc))
    return TrainingSettings.from_yaml(path)


def test_a_real_load_refuses_the_cohort_on_another_model_and_admits_it_on_its_own(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"workflow\.cohort: kspace_filling"):
        _load(tmp_path, cohort=DECLARED, model_type="unet")
    declared = _load(tmp_path, cohort=DECLARED)
    assert declared.workflow.cohort == Cohort.KSPACE_FILLING
    assert cohort_scope.is_kspace_filling_cohort(declared)
    undeclared = _load(tmp_path)
    assert undeclared.workflow.cohort is None
    assert not cohort_scope.is_kspace_filling_cohort(undeclared)


def test_a_real_load_refuses_a_near_miss_cohort_value(tmp_path) -> None:
    with pytest.raises(ValueError, match="kspace_filling"):
        _load(tmp_path, cohort="Kspace_Filling")


# ---- the corpus ------------------------------------------------------------------------

_SKIPPED = ("outputs", "results")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # the safe loader, in C when built


@pytest.fixture(scope="module")
def corpus() -> list[tuple[str, object]]:
    root = REPO / "experiments"
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.suffix in (".yaml", ".yml") and p.relative_to(root).parts[0] not in _SKIPPED
    )
    return [(str(p.relative_to(REPO)), yaml.load(p.read_text(), Loader=_LOADER)) for p in paths]


def _declares(doc: object) -> bool:
    block = doc.get("workflow") if isinstance(doc, dict) else None
    return isinstance(block, dict) and block.get("cohort") == DECLARED


def _model_type(doc: object) -> object:
    block = doc.get("model") if isinstance(doc, dict) else None
    return block.get("model_type") if isinstance(block, dict) else None


def check_corpus(predicate, docs: list[tuple[str, object]]) -> tuple[int, int]:
    """(members, kspace_cold_diffusion arms that do not declare); raises when the rule drifts."""
    declared = {p for p, d in docs if _declares(d)}
    members = {p for p, d in docs if predicate(d)}
    assert members == declared, (sorted(members ^ declared)[:5], len(members ^ declared))
    wrong_model = sorted(p for p, d in docs if p in declared and _model_type(d) != OWN_MODEL)
    assert not wrong_model, wrong_model[:5]
    undeclared = {p for p, d in docs if _model_type(d) == OWN_MODEL and p not in declared}
    assert undeclared, "no kspace_cold_diffusion arm outside the cohort to test the rule against"
    return len(members), len(undeclared)


def test_the_corpus_is_in_the_cohort_exactly_where_it_declares_it(corpus) -> None:
    members, undeclared = check_corpus(cohort_scope.is_kspace_filling_cohort, corpus)
    assert members > 0 and undeclared > 0


def test_a_return_to_the_model_type_rule_turns_the_corpus_red(corpus, monkeypatch) -> None:
    monkeypatch.setattr(cohort_scope, "KSPACE_FILLING_COHORT", {MODEL_PATH: OWN_MODEL})
    with pytest.raises(AssertionError):
        check_corpus(cohort_scope.is_kspace_filling_cohort, corpus)

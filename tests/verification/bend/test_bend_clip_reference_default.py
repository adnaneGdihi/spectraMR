"""The clip_reference a run applies, stamps and hands on matches ``construct/clip_reference_default``.

The generator's read-and-validate statements in ``build.reverse_config.build_reverse_config``,
its hand-on in ``_sampler_kwargs`` and the ``cold_diffusion`` block of
``collect_run_provenance`` are located by ``ast`` and executed as written, without building
a model; ``ColdMRISampler`` and ``PhysicsInformedColdDiffusion`` are bound through their real
signatures. Each reader's live default is read the same way.
"""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool

from spectramr.infrastructure.logging import provenance
from spectramr.models.diffusion.cold_mri_sampler import ColdMRISampler
from spectramr.models.diffusion.kspace_process import (
    DEFAULT_CLIP_REFERENCE,
    VALID_CLIP_REFERENCES,
    PhysicsInformedColdDiffusion,
)
from spectramr.models.generators import kspace_cold_diffusion_generator as gen
from spectramr.models.generators.kspace_cold_diffusion.init_stages import reverse_config

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "construct" / "clip_reference_default" / "model.bend"
KEY = "output_kspace_clip_reference"
VALUES = sorted({*VALID_CLIP_REFERENCES, "not_a_reference"})
ID = {v: i for i, v in enumerate(VALUES)}
DECLS: list[str | None] = [None, *VALUES]
Edit = Callable[[list[ast.stmt]], None]


def _blocks(node: ast.AST) -> list[list[ast.stmt]]:
    return [b for n in ast.walk(node) for f in ("body", "orelse", "finalbody")
            if isinstance(b := getattr(n, f, None), list)]  # fmt: skip


def _stmts(func: Any, pred: Callable[[ast.stmt], bool], count: int = 1) -> list[ast.stmt]:
    """``count`` statements of ``func``'s own source, starting at the one ``pred`` selects."""
    fn = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    hits = [body[i : i + count] for body in _blocks(fn) for i, s in enumerate(body) if pred(s)]
    assert len(hits) == 1, f"{len(hits)} statements of {func.__qualname__} match"
    return hits[0]


def _assigns(attr: str) -> Callable[[ast.stmt], bool]:
    return lambda s: isinstance(s, ast.Assign) and attr in ast.unparse(s.targets[0])


APPLY = _stmts(reverse_config.build_reverse_config, _assigns("self._clip_reference"), 2)
HAND_ON = _stmts(gen.KSpaceColdDiffusionGenerator._sampler_kwargs, _assigns("'clip_reference'"))
STAMP = _stmts(provenance.collect_run_provenance,
               lambda s: isinstance(s, ast.Try) and KEY in ast.unparse(s))[0].body  # fmt: skip


def _run(stmts: list[ast.stmt], edit: Edit | None, **ns: Any) -> dict[str, Any]:
    body = copy.deepcopy(stmts)
    if edit:
        edit(body)
    code = compile(
        ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "<ast>", "exec"
    )
    exec(code, ns)
    return ns


def python_apply(decl: str | None, edit: Edit | None = None) -> int:
    kwargs = {} if decl is None else {KEY: decl}
    try:
        ns = _run(
            APPLY,
            edit,
            self=SimpleNamespace(),
            kwargs=kwargs,
            VALID_CLIP_REFERENCES=VALID_CLIP_REFERENCES,
            DEFAULT_CLIP_REFERENCE=DEFAULT_CLIP_REFERENCE,
        )
    except ValueError:
        return 0
    return 100 + ID[ns["self"]._clip_reference]


def python_stamp(case: tuple[str | None, bool], edit: Edit | None = None) -> int:
    decl, diffusion = case
    model = SimpleNamespace(
        model_kwargs={} if decl is None else {KEY: decl}, model_type="kspace_cold_diffusion"
    )
    cfg = SimpleNamespace(
        training=SimpleNamespace(diffusion=SimpleNamespace() if diffusion else None), model=model
    )
    block = _run(STAMP, edit, config=cfg, record={})["record"].get("cold_diffusion", {})
    return 100 + ID[block["clip_reference"]] if "clip_reference" in block else 0


def _signature_default(ctor: Any, got: str | None) -> str:
    extra = {} if got is None else {"clip_reference": got}
    bound = inspect.signature(ctor).bind_partial(None, model=None, num_timesteps=1, **extra)
    bound.apply_defaults()
    return bound.arguments["clip_reference"]


READERS: dict[str, Callable[[str | None, Edit | None], str]] = {
    "hand_on": lambda got, edit: _run(
        HAND_ON,
        edit,
        self=SimpleNamespace() if got is None else SimpleNamespace(_clip_reference=got),
        sampler_kwargs={},
        DEFAULT_CLIP_REFERENCE=DEFAULT_CLIP_REFERENCE,
    )["sampler_kwargs"]["clip_reference"],
    "sampler": lambda got, _: _signature_default(ColdMRISampler.__init__, got),
    "process": lambda got, _: _signature_default(PhysicsInformedColdDiffusion.__init__, got),
}


def python_passed(case: tuple[str, str | None], edit: Edit | None = None) -> int:
    return ID[READERS[case[0]](case[1], edit)]


DEFAULTS = {
    "apply": VALUES[python_apply(None) - 100],
    "stamp": VALUES[python_stamp((None, True)) - 100],
    **{r: READERS[r](None, None) for r in READERS},
}
STAMP_CASES = [(d, f) for d in DECLS for f in (True, False)]
PASS_CASES = [(r, g) for r in READERS for g in [None, *sorted(VALID_CLIP_REFERENCES)]]


def _some(v: str | None) -> str:
    return "None{}" if v is None else f"Some{{{ID[v]}}}"


def _valid(v: str | None) -> str:
    return bend_bool(v in VALID_CLIP_REFERENCES)


DEFS = (
    "def ea(a: M.Applied) -> U32:\n  match a:\n    case M.Applied{v}:\n      (100 + v : U32)\n"
    "    case M.Refused{}:\n      0\n\n"
    "def es(s: M.Stamp) -> U32:\n  match s:\n    case M.Stamped{v}:\n      (100 + v : U32)\n"
    "    case M.Unstamped{}:\n      0\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list[int]]:
    d = DEFAULTS
    calls = [f"ea(M.apply({_some(x)}, {_valid(x)}, {_valid(d['apply'])}, {ID[d['apply']]}))"
             for x in DECLS]  # fmt: skip
    calls += [f"es(M.stamp({_some(x)}, {ID[d['stamp']]}, {bend_bool(f)}))" for x, f in STAMP_CASES]
    calls += [f"M.passed({_some(g)}, {ID[d[r]]})" for r, g in PASS_CASES]
    program = (
        "import Base\nimport ./model.bend as M\n\n" + DEFS
        + "\ndef main() -> List<U32>:\n  [" + ", ".join(calls) + "]\n"
    )  # fmt: skip
    out = bend_cases("clip_reference", program, model=MODEL)
    a, s = len(DECLS), len(DECLS) + len(STAMP_CASES)
    return {"apply": out[:a], "stamp": out[a:s], "passed": out[s:]}


def test_apply_matches_the_proven_model(bend_side) -> None:
    assert_agrees(DECLS, python_apply, bend_side["apply"])
    assert_covers([v > 0 for v in bend_side["apply"]], [True, False], "apply route")


def test_stamp_matches_the_proven_model(bend_side) -> None:
    assert_agrees(STAMP_CASES, python_stamp, bend_side["stamp"])
    assert_covers([v > 0 for v in bend_side["stamp"]], [True, False], "stamp route")


def test_hand_on_matches_the_proven_model(bend_side) -> None:
    assert_agrees(PASS_CASES, python_passed, bend_side["passed"])
    assert_covers([g is None for _, g in PASS_CASES], [True, False], "hand-on route")


def test_every_reader_defaults_to_one_value() -> None:
    assert len(set(DEFAULTS.values())) == 1, DEFAULTS


def _literal_defaults(
    stmt_sites: dict[str, list[ast.stmt]] | None = None, ctors: dict[str, Any] | None = None
) -> list[str]:
    """Readers whose default is still a string literal rather than a read of the owner."""
    found = []
    for site, stmts in (stmt_sites or {"apply": APPLY, "hand_on": HAND_ON, "stamp": STAMP}).items():
        calls = [n for s in stmts for n in ast.walk(s) if isinstance(n, ast.Call)]
        if any(isinstance(a, ast.Constant) and a.value == DEFAULTS["apply"]
               for c in calls for a in c.args[1:]):  # fmt: skip
            found.append(site)
    ctors = ctors or {"sampler": ColdMRISampler, "process": PhysicsInformedColdDiffusion}
    for site, ctor in ctors.items():
        args = ast.parse(textwrap.dedent(inspect.getsource(ctor))).body[0]
        init = next(n for n in args.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        names = [a.arg for a in init.args.args[-len(init.args.defaults) :]]
        node = init.args.defaults[names.index("clip_reference")]
        if isinstance(node, ast.Constant):
            found.append(site)
    return found


def test_one_owner_names_the_default() -> None:
    from spectramr.models.diffusion import kspace_process

    assert kspace_process.DEFAULT_CLIP_REFERENCE in VALID_CLIP_REFERENCES
    assert not _literal_defaults()


def test_planted_literal_default_is_caught() -> None:
    literal = ast.Constant(DEFAULTS["apply"])
    sites = {}
    for name, stmts in {"apply": APPLY, "hand_on": HAND_ON, "stamp": STAMP}.items():
        body = copy.deepcopy(stmts)
        calls = [n for s in body for n in ast.walk(s) if isinstance(n, ast.Call)]
        for n in [c for c in calls if len(c.args) > 1]:
            n.args[-1] = literal
        sites[name] = body
    assert sorted(_literal_defaults(sites)) == ["apply", "hand_on", "stamp"]

    class Sampler:
        def __init__(self, clip_reference: str = "band_local") -> None: ...

    assert _literal_defaults({}, {"sampler": Sampler}) == ["sampler"]


def _calls(test: Callable[[ast.Call], bool], edit: Callable[[ast.Call], None]) -> Edit:
    def apply(body: list[ast.stmt]) -> None:
        for n in [n for s in body for n in ast.walk(s) if isinstance(n, ast.Call) and test(n)]:
            edit(n)

    return apply


def _is_get(n: ast.Call) -> bool:
    return isinstance(n.func, ast.Attribute) and n.func.attr == "get" and ast.literal_eval(
        n.args[0]) == KEY if n.args and isinstance(n.args[0], ast.Constant) else False  # fmt: skip


def _other() -> str:
    return next(v for v in sorted(VALID_CLIP_REFERENCES) if v != DEFAULTS["apply"])


def _ignore_declared(n: ast.Call) -> None:
    n.func = ast.Attribute(value=ast.Dict(keys=[], values=[]), attr="get", ctx=ast.Load())


def _admit_unknown(body: list[ast.stmt]) -> None:
    body[1].test = ast.Constant(False)


def _stamp_without_diffusion(body: list[ast.stmt]) -> None:
    for n in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(n, ast.If) and "diffusion is not None" in ast.unparse(n.test):
            n.test = ast.Constant(True)


def _set_default(i: int) -> Callable[[ast.Call], None]:
    return lambda n: n.args.__setitem__(i, ast.Constant(_other()))


_MUTANTS: dict[str, tuple[Callable[..., int], list, str, Edit]] = {
    "declared_ignored": (python_apply, DECLS, "apply", _calls(_is_get, _ignore_declared)),
    "unknown_admitted": (python_apply, DECLS, "apply", _admit_unknown),
    "default_literal_drifts": (python_apply, DECLS, "apply", _calls(_is_get, _set_default(1))),
    "stamp_records_the_default": (python_stamp, STAMP_CASES, "stamp", _calls(_is_get, _ignore_declared)),
    "stamped_without_diffusion": (python_stamp, STAMP_CASES, "stamp", _stamp_without_diffusion),
    "hand_on_default_drifts": (
        python_passed, PASS_CASES, "passed",
        _calls(lambda n: ast.unparse(n.func) == "getattr", _set_default(2)),
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutant_is_caught(name, bend_side) -> None:
    fn, cases, side, edit = _MUTANTS[name]
    assert any(fn(c, edit) != b for c, b in zip(cases, bend_side[side], strict=True))


def test_planted_passed_value_dropped_is_caught(bend_side, monkeypatch) -> None:
    # The sampler drops what it is handed and keeps its own default.
    monkeypatch.setitem(READERS, "sampler", lambda got, _: READERS["process"](None, None))
    pairs = zip(PASS_CASES, bend_side["passed"], strict=True)
    assert any(python_passed(c) != b for c, b in pairs if c[1] is not None)

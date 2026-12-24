"""Planted violations for the layer-direction fitness function (NN15, #1398).

``tests/architecture/test_layer_direction.py`` was elected sole owner of import
direction, and the five ``emit`` blocks that enforced it in
``scripts/ci/check_layering.sh`` were deleted in the same change.  An election is
only safe if the winner is watched catching what the loser caught, so every rule
this table carries is planted here -- **in both shapes**, because shape is the
whole reason the election went this way:

* **top-of-file, column 0** -- the only shape the deleted greps could ever see
  (each was anchored at ``^``).
* **function-local, indented** -- structurally invisible to those greps.  The two
  real violations the election surfaced are exactly this shape, both at col 8 in
  ``application/use_cases/hpo_use_case.py`` (#1398).

The tests below therefore come in pairs: ``test_detects_*`` asserts the plant is
caught, and ``test_removing_*`` mutates the rule table and asserts the same plant
goes UNCAUGHT.  A plant no mutation kills is not a demonstration.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DETECTOR = _REPO_ROOT / "tests" / "architecture" / "test_layer_direction.py"


def _load_detector():
    """Import the detector by path, under a name pytest will not re-collect."""
    spec = importlib.util.spec_from_file_location(
        "tests.architecture._layer_direction_detector", _DETECTOR
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load the layer-direction detector at {_DETECTOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


det = _load_detector()


def _plant(tmp_path: Path, files: dict[str, str]) -> Path:
    """Write a synthetic ``src/spectramr/`` tree and return its scan root."""
    src_root = tmp_path / "src" / "spectramr"
    for rel, body in files.items():
        target = src_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    return src_root


def _scan(src_root: Path) -> set[tuple[str, str]]:
    return {(v["file"], v["import"]) for v in det._scan_violations(src_root)}


def _top_level(module: str) -> str:
    return f"from {module} import thing\n"


def _function_local(module: str) -> str:
    """The col-8 shape: an import inside a method body, indented."""
    return f"class C:\n    def m(self):\n        from {module} import thing\n        return thing\n"


# (source layer, forbidden module, why the rule exists)
FORBIDDEN = [
    ("infrastructure", "spectramr.pipelines.train"),
    ("infrastructure", "spectramr.cli.app"),
    # infrastructure -> application: a rule NEITHER checker had before #1398.
    ("infrastructure", "spectramr.application.use_cases.train_use_case"),
    ("application", "spectramr.pipelines.hpo"),
    ("application", "spectramr.cli.app"),
    ("pipelines", "spectramr.cli.app"),
    # config -> data: the schemas validate values, they never ask the data layer what is registered.
    ("config", "spectramr.data.splits.few_shot"),
    ("config", "spectramr.data.builders.dataset_routes"),
    # core/domain -> data: data binds into them through seams (core/dataset_type_names.py).
    ("core", "spectramr.data.builders.dataset_routes"),
    ("domain", "spectramr.data.splits.few_shot"),
]

# Imports that are legal in the same layers -- a detector that fires on these is
# worse than none, because every real finding then reads as noise.
ALLOWED = [
    ("infrastructure", "spectramr.models.registry"),
    ("infrastructure", "spectramr.core.compute_device"),
    ("infrastructure", "spectramr.domain.services.services"),
    ("application", "spectramr.infrastructure.di.di_container"),
    ("application", "spectramr.models.registry"),
    ("pipelines", "spectramr.application.use_cases.train_use_case"),
    ("pipelines", "spectramr.infrastructure.di.di_container"),
    ("data", "spectramr.config.schemas.data"),
]

SHAPES = {"top_level": _top_level, "function_local": _function_local}


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("layer,module", FORBIDDEN, ids=lambda v: v.replace(".", "_"))
def test_detects_forbidden_import(tmp_path, layer: str, module: str, shape: str) -> None:
    """Every forbidden edge is caught, in both the col-0 and the indented shape."""
    rel = f"{layer}/planted.py"
    found = _scan(_plant(tmp_path, {rel: SHAPES[shape](module)}))
    assert (f"spectramr/{rel}", module) in found, (
        f"{shape} import of {module} from {layer}/ was NOT detected; found={found}"
    )


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("layer,module", ALLOWED, ids=lambda v: v.replace(".", "_"))
def test_allows_inward_import(tmp_path, layer: str, module: str, shape: str) -> None:
    """Control: legal inward imports must not fire, in either shape."""
    rel = f"{layer}/planted.py"
    assert _scan(_plant(tmp_path, {rel: SHAPES[shape](module)})) == set()


@pytest.mark.parametrize("layer,module", FORBIDDEN, ids=lambda v: v.replace(".", "_"))
def test_detects_plain_import_statement(tmp_path, layer: str, module: str) -> None:
    """``import x.y`` has no symbol list; it must be caught like ``from x import y``."""
    rel = f"{layer}/planted.py"
    found = _scan(_plant(tmp_path, {rel: f"import {module}\n"}))
    assert (f"spectramr/{rel}", module) in found


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("layer,module", FORBIDDEN, ids=lambda v: v.replace(".", "_"))
def test_removing_the_rule_lets_the_plant_through(
    tmp_path, monkeypatch, layer: str, module: str, shape: str
) -> None:
    """Mutation: drop the source layer's key and the same plant must go UNCAUGHT.

    This is what makes the plant above a demonstration rather than an assertion.
    If the plant still fails with its rule deleted, something else is catching it
    and the rule is not the thing under test.
    """
    table = {k: v for k, v in det.LAYER_FORBIDDEN.items() if k != f"spectramr.{layer}"}
    monkeypatch.setattr(det, "LAYER_FORBIDDEN", table)
    rel = f"{layer}/planted.py"
    assert _scan(_plant(tmp_path, {rel: SHAPES[shape](module)})) == set()


@pytest.mark.parametrize("layer,module", FORBIDDEN, ids=lambda v: v.replace(".", "_"))
def test_narrowing_the_rule_lets_the_plant_through(
    tmp_path, monkeypatch, layer: str, module: str
) -> None:
    """Mutation: keep the key, drop only THIS forbidden target.

    Distinguishes "the layer is audited" from "this specific edge is audited" --
    without it, one over-broad entry would score every edge in the layer green.
    """
    key = f"spectramr.{layer}"
    target = ".".join(module.split(".")[:2])
    table = dict(det.LAYER_FORBIDDEN)
    table[key] = [f for f in table[key] if f != target]
    monkeypatch.setattr(det, "LAYER_FORBIDDEN", table)
    rel = f"{layer}/planted.py"
    assert _scan(_plant(tmp_path, {rel: _top_level(module)})) == set()


def test_outer_layers_are_actually_in_the_table() -> None:
    """The election is void if the winner never gained the loser's source layers."""
    missing = [
        layer
        for layer in ("spectramr.infrastructure", "spectramr.application", "spectramr.pipelines")
        if layer not in det.LAYER_FORBIDDEN
    ]
    assert not missing, (
        f"{missing} absent from LAYER_FORBIDDEN, but the matching emit blocks were "
        "deleted from scripts/ci/check_layering.sh -- those rules are now unenforced."
    )


# ---------------------------------------------------------------------------
# Non-package repo trees (D01#16)
#
# `_scan_nonpackage_imports` is the SECOND rule this file owns, and until this
# section it had never been watched fail: it took no scan root, so it could not
# be pointed at a planted tree, and it looked only for the literal name
# `scripts`.  It recorded zero violations for its whole life while two real ones
# sat at `cli/app.py:474,487` -- function-local, importing `tools`.
# ---------------------------------------------------------------------------


def _scan_np(src_root: Path) -> set[tuple[str, str]]:
    return {(v["file"], v["import"]) for v in det._scan_nonpackage_imports(src_root)}


# One entry per name in NONPACKAGE_ROOTS. Parametrised off the frozenset itself,
# so adding a name without a plant is impossible.
NONPACKAGE_SHAPES = {
    "top_level": lambda m: _top_level(m),
    "function_local": lambda m: _function_local(m),
    "plain_import": lambda m: f"import {m}\n",
    "plain_import_local": lambda m: f"def f():\n    import {m}\n    return {m}\n",
}


@pytest.mark.parametrize("shape", list(NONPACKAGE_SHAPES))
@pytest.mark.parametrize("root", sorted(det.NONPACKAGE_ROOTS))
def test_detects_nonpackage_import(tmp_path, root: str, shape: str) -> None:
    """Every non-wheel tree is caught, in all four import shapes."""
    module = f"{root}.some_module"
    found = _scan_np(_plant(tmp_path, {"cli/planted.py": NONPACKAGE_SHAPES[shape](module)}))
    assert ("spectramr/cli/planted.py", module) in found, (
        f"{shape} import of {module} was NOT detected; found={found}"
    )


@pytest.mark.parametrize("root", sorted(det.NONPACKAGE_ROOTS))
def test_the_bare_root_name_is_caught_not_only_a_submodule(tmp_path, root: str) -> None:
    """``import tools`` with no dot must fire; the match is on the first segment."""
    found = _scan_np(_plant(tmp_path, {"cli/planted.py": f"import {root}\n"}))
    assert ("spectramr/cli/planted.py", root) in found


@pytest.mark.parametrize("shape", list(NONPACKAGE_SHAPES))
@pytest.mark.parametrize("root", sorted(det.NONPACKAGE_ROOTS))
def test_the_in_package_namesake_is_not_a_violation(tmp_path, root: str, shape: str) -> None:
    """Negative control, and the reason the match is first-segment-only.

    ``src/spectramr/tools/`` genuinely exists, and ``spectramr.tools`` is a perfectly
    legal import. A substring or ``endswith`` match would conflate the two and
    make every in-package import of it read as a wheel-breaking violation.
    """
    module = f"spectramr.{root}.some_module"
    body = NONPACKAGE_SHAPES[shape](module)
    assert _scan_np(_plant(tmp_path, {"cli/planted.py": body})) == set()


@pytest.mark.parametrize("root", sorted(det.NONPACKAGE_ROOTS))
def test_removing_the_root_lets_the_plant_through(tmp_path, monkeypatch, root: str) -> None:
    """Mutation: drop the name from the set and the same plant must go UNCAUGHT.

    Without this, one over-broad name would score every other root green.
    """
    monkeypatch.setattr(det, "NONPACKAGE_ROOTS", det.NONPACKAGE_ROOTS - {root})
    body = _function_local(f"{root}.some_module")
    assert _scan_np(_plant(tmp_path, {"cli/planted.py": body})) == set()


RELATIVE_SHAPES = {
    "relative_top_level": lambda r: f"from .{r} import thing\n",
    "relative_function_local": lambda r: (
        f"def f():\n    from .{r} import thing\n    return thing\n"
    ),
    "relative_parent": lambda r: f"from ..{r} import thing\n",
}


@pytest.mark.parametrize("shape", list(RELATIVE_SHAPES))
@pytest.mark.parametrize("root", sorted(det.NONPACKAGE_ROOTS))
def test_a_relative_import_of_the_namesake_is_not_a_violation(
    tmp_path, root: str, shape: str
) -> None:
    """Negative control: ``ast`` drops the dots, so ``.tools`` arrives as ``tools``.

    ``ImportFrom.module`` is the bare name for a relative import, which is
    exactly the string the first-segment match looks for -- so the naive scanner
    condemned ``from .tools import x``, a legal in-package import of the real
    ``src/spectramr/tools/``. A relative import cannot reach a repo-root tree by
    construction, so ``absolute_only`` skips them.
    """
    body = RELATIVE_SHAPES[shape](root)
    assert _scan_np(_plant(tmp_path, {"cli/pkg/planted.py": body})) == set()
    # Discrimination: the plant is not vacuously green. The same file written
    # with the absolute spelling of the same name IS caught, so the scanner does
    # reach this path and the clean result is the ``level`` skip, not a no-op.
    absolute = body.replace(f"from ..{root} ", f"from {root} ").replace(
        f"from .{root} ", f"from {root} "
    )
    assert _scan_np(_plant(tmp_path, {"cli/pkg/planted.py": absolute})) == {
        ("spectramr/cli/pkg/planted.py", root)
    }


def test_dropping_the_level_skip_makes_the_relative_plant_fire(tmp_path, monkeypatch) -> None:
    """Mutation on the fix itself: without ``absolute_only`` the control goes red.

    ``_collect_imports`` defaults to keeping relative nodes because
    ``_scan_violations`` needs them harmless; patching the call site back to the
    default is the one-line regression this guards.
    """
    real = det._collect_imports
    monkeypatch.setattr(det, "_collect_imports", lambda tree, **kw: real(tree))
    body = "from .tools import thing\n"
    assert _scan_np(_plant(tmp_path, {"cli/pkg/planted.py": body})) == {
        ("spectramr/cli/pkg/planted.py", "tools")
    }


def test_a_name_that_merely_looks_like_a_root_is_not_caught(tmp_path) -> None:
    """``toolsuite`` shares a prefix with ``tools`` and is a third-party name."""
    lookalikes = "\n".join(f"import {r}suite" for r in sorted(det.NONPACKAGE_ROOTS))
    assert _scan_np(_plant(tmp_path, {"cli/planted.py": lookalikes + "\n"})) == set()


def test_the_scan_reaches_every_layer_not_only_cli(tmp_path) -> None:
    """The rule is tree-wide: it keys on no layer, unlike LAYER_FORBIDDEN.

    A file in a directory absent from LAYER_FORBIDDEN (``spectramr/core``'s
    siblings, plugin trees) must still be scanned, or the rule silently applies
    to a subset of the package.
    """
    planted = {f"{d}/planted.py": _top_level("scripts.ci.thing") for d in ("core", "unlisted")}
    found = _scan_np(_plant(tmp_path, planted))
    assert found == {
        ("spectramr/core/planted.py", "scripts.ci.thing"),
        ("spectramr/unlisted/planted.py", "scripts.ci.thing"),
    }


def test_the_recorded_app_py_sites_are_the_function_local_shape() -> None:
    """Pin what makes this row a detector row and not a code row.

    Both live hits are indented, so no ``^``-anchored grep in
    ``check_layering.sh`` could ever have seen them -- and the AST table could
    not either, because it is keyed entirely on ``spectramr.*`` prefixes and
    ``tools`` is not one.
    """
    src = _REPO_ROOT / "src" / "spectramr" / "cli" / "commands" / "list_features.py"
    if not src.exists():  # pragma: no cover - file renamed/removed
        pytest.skip(f"{src} no longer exists")
    offenders = [
        line
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith(("from tools.", "import tools"))
    ]
    assert offenders, "the recorded tools imports vanished -- un-baseline them"
    assert all(line.startswith(" ") for line in offenders), (
        f"a column-0 tools import appeared in {src.name}: {offenders}"
    )


def test_every_recorded_nonpackage_entry_names_a_root_in_the_set() -> None:
    """An allowlist entry for a root the scanner no longer knows exempts nothing.

    The stale-entry gate in the detector catches a vanished *import*; this
    catches a vanished *rule*, which would leave the entry looking like coverage.
    """
    _, nonpackage_known = det._load_allowlist()
    orphans = [e for e in nonpackage_known if e["import"].split(".")[0] not in det.NONPACKAGE_ROOTS]
    assert not orphans, (
        f"{orphans} are recorded as exemptions but their root is not in "
        "NONPACKAGE_ROOTS, so nothing would flag them if the exemption were removed."
    )


def test_an_unrecognised_allowlist_key_is_named_not_silently_dropped(tmp_path, monkeypatch):
    """A half-applied key rename must say so.

    ``data.get(key, [])`` turns a typo into an empty allowlist. That reddens the
    gate -- loud -- but it reports "N NEW violations" and names the wrong cause,
    sending the reader to the code instead of to the one-word typo.
    """
    import json

    bad = tmp_path / "_known_violations.json"
    bad.write_text(json.dumps({"layer_direction": [], "scripts_imports": []}))
    monkeypatch.setattr(det, "VIOLATIONS_FILE", bad)
    with pytest.raises(AssertionError, match="unrecognised top-level key"):
        det._load_allowlist()


# ---------------------------------------------------------------------------
# #2340: data/ may import the physics SSOT, and nothing else from infrastructure.
# Each carve-out plant comes with its mutation: with LAYER_EXEMPT emptied, the
# same physics import must be caught again.
# ---------------------------------------------------------------------------

DATA_PHYSICS = [
    "spectramr.infrastructure.physics.fft_ops",
    "spectramr.infrastructure.physics.coil_sensitivity",
]
DATA_STILL_FORBIDDEN = [
    "spectramr.infrastructure.errors",
    "spectramr.infrastructure.io.adapters",
    "spectramr.infrastructure.training.utils.kspace_masks",
    # A sibling whose name merely STARTS with "physics" is not the SSOT.
    "spectramr.infrastructure.physics_extras",
]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("module", DATA_PHYSICS)
def test_data_may_import_the_physics_ssot(tmp_path, module: str, shape: str) -> None:
    assert _scan(_plant(tmp_path, {"data/planted.py": SHAPES[shape](module)})) == set()


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("module", DATA_STILL_FORBIDDEN)
def test_the_carve_out_does_not_widen_past_physics(tmp_path, module: str, shape: str) -> None:
    found = _scan(_plant(tmp_path, {"data/planted.py": SHAPES[shape](module)}))
    assert ("spectramr/data/planted.py", module) in found


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("module", DATA_PHYSICS)
def test_removing_the_carve_out_catches_the_physics_import_again(
    tmp_path, monkeypatch, module: str, shape: str
) -> None:
    monkeypatch.setattr(det, "LAYER_EXEMPT", {})
    found = _scan(_plant(tmp_path, {"data/planted.py": SHAPES[shape](module)}))
    assert ("spectramr/data/planted.py", module) in found


# core/ and domain/ may import fft_ops (rule 2's one owner) and nothing else upward.
CORE_STILL_FORBIDDEN = [
    "spectramr.infrastructure.physics.differentiable_bloch",
    "spectramr.infrastructure.physics.fft_ops_extras",
    "spectramr.infrastructure.errors",
]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("layer", ["core", "domain"])
def test_core_and_domain_may_import_fft_ops(tmp_path, layer: str, shape: str) -> None:
    module = "spectramr.infrastructure.physics.fft_ops"
    assert _scan(_plant(tmp_path, {f"{layer}/planted.py": SHAPES[shape](module)})) == set()


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("module", CORE_STILL_FORBIDDEN)
@pytest.mark.parametrize("layer", ["core", "domain"])
def test_the_fft_ops_carve_out_does_not_widen(
    tmp_path, layer: str, module: str, shape: str
) -> None:
    found = _scan(_plant(tmp_path, {f"{layer}/planted.py": SHAPES[shape](module)}))
    assert (f"spectramr/{layer}/planted.py", module) in found


@pytest.mark.parametrize("layer", ["core", "domain"])
def test_removing_the_fft_ops_carve_out_catches_it_again(tmp_path, monkeypatch, layer: str) -> None:
    monkeypatch.setattr(
        det, "LAYER_EXEMPT", {k: v for k, v in det.LAYER_EXEMPT.items() if k.endswith(".data")}
    )
    module = "spectramr.infrastructure.physics.fft_ops"
    found = _scan(_plant(tmp_path, {f"{layer}/planted.py": _top_level(module)}))
    assert (f"spectramr/{layer}/planted.py", module) in found


def test_the_key_guard_accepts_the_real_file() -> None:
    """Discrimination: the guard above must not fire on the committed allowlist."""
    layer_known, nonpackage_known = det._load_allowlist()
    # Assert on ``layer_direction`` only. ``nonpackage_imports`` is one entry of
    # live debt (#1492); pinning it non-empty would turn paying that debt off
    # into a red test whose message names the wrong thing -- a gate that
    # punishes the fix is the facade shape non-negotiable 16 is about.
    assert layer_known, "the real allowlist read back empty"
    assert isinstance(nonpackage_known, list)


# ---------------------------------------------------------------------------
# config -> data, every import shape (#4627 review). The plant sits at
# config/schemas/data/, the real home of identity_rules.py, so four dots reach
# the spectramr root and a relative import has a real package to resolve against.
# ---------------------------------------------------------------------------

_DATA_TREE = {
    "data/__init__.py": "",
    "data/splits/__init__.py": "",
    "data/splits/few_shot.py": "",
    "config/__init__.py": "",
    "config/schemas/__init__.py": "",
    "config/schemas/data/__init__.py": "",
    "config/schemas/data/identity_rules.py": "",
}
_CONFIG_PLANT = "config/schemas/data/planted.py"

CONFIG_DATA_SHAPES = {
    "from_root_import_package": "from spectramr import data\n",
    "from_root_import_package_aliased": "from spectramr import data as d\n",
    "from_package_import_module": "from spectramr.data.splits import few_shot\n",
    "plain_import_aliased": "import spectramr.data.splits.few_shot as r\n",
    "type_checking": (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n    from spectramr.data.splits import few_shot\n"
    ),
    "relative_module": "from ....data.splits import few_shot\n",
    "relative_bare_package": "from .... import data\n",
    "relative_function_local": "def f():\n    from ....data import splits\n    return splits\n",
    "importlib_attribute": (
        "import importlib\nm = importlib.import_module('spectramr.data.splits.few_shot')\n"
    ),
    "importlib_aliased_module": "import importlib as il\nm = il.import_module('spectramr.data')\n",
    "import_module_from_import": (
        "from importlib import import_module\nm = import_module('spectramr.data.splits')\n"
    ),
    "import_module_aliased_function": (
        "from importlib import import_module as load\nm = load('spectramr.data')\n"
    ),
    "dunder_import": "m = __import__('spectramr.data.splits')\n",
    "importlib_in_lambda": (
        "import importlib\nload = lambda: importlib.import_module('spectramr.data.splits')\n"
    ),
    "importlib_in_comprehension": (
        "import importlib\nms = [importlib.import_module('spectramr.data') for _ in range(1)]\n"
    ),
    "importlib_relative_literal_package": (
        "import importlib\n"
        "m = importlib.import_module('....data.splits', 'spectramr.config.schemas.data')\n"
    ),
    "importlib_relative_dunder_package": (
        "import importlib\nm = importlib.import_module('....data', package=__package__)\n"
    ),
}


def _edges(src_root: Path) -> set[tuple[str, str]]:
    return {(v["file"], v["forbidden_layer"]) for v in det._scan_violations(src_root)}


@pytest.mark.parametrize("shape", list(CONFIG_DATA_SHAPES))
def test_detects_config_to_data_in_every_shape(tmp_path, shape: str) -> None:
    files = {**_DATA_TREE, _CONFIG_PLANT: CONFIG_DATA_SHAPES[shape]}
    found = _edges(_plant(tmp_path, files))
    assert (f"spectramr/{_CONFIG_PLANT}", "spectramr.data") in found, (
        f"{shape}: config -> data NOT detected; found={found}"
    )


@pytest.mark.parametrize("shape", list(CONFIG_DATA_SHAPES))
def test_dropping_config_to_data_lets_every_shape_through(tmp_path, monkeypatch, shape) -> None:
    table = dict(det.LAYER_FORBIDDEN)
    table["spectramr.config"] = [f for f in table["spectramr.config"] if f != "spectramr.data"]
    monkeypatch.setattr(det, "LAYER_FORBIDDEN", table)
    files = {**_DATA_TREE, _CONFIG_PLANT: CONFIG_DATA_SHAPES[shape]}
    assert _edges(_plant(tmp_path, files)) == set()


# Legal imports a text match on "data" would misfire on. The first is the real
# shape at config/schemas/training/meta_learning.py:11.
CONFIG_DATA_ALLOWED = {
    "relative_sibling_config_package": (
        "config/schemas/training/planted.py",
        "from ..data import identity_rules\n",
    ),
    "relative_bare_sibling": ("config/schemas/training/planted.py", "from .. import data\n"),
    "absolute_config_package": (
        _CONFIG_PLANT,
        "from spectramr.config.schemas import data\n",
    ),
    "importlib_config_package": (
        _CONFIG_PLANT,
        "import importlib\nm = importlib.import_module('spectramr.config.schemas.data')\n",
    ),
    "importlib_relative_inside_config": (
        _CONFIG_PLANT,
        "import importlib\nm = importlib.import_module('.identity_rules', __package__)\n",
    ),
}


@pytest.mark.parametrize("case", list(CONFIG_DATA_ALLOWED))
def test_legal_config_data_lookalikes_stay_green(tmp_path, case: str) -> None:
    rel, body = CONFIG_DATA_ALLOWED[case]
    files = {**_DATA_TREE, "config/schemas/training/__init__.py": "", rel: body}
    assert _edges(_plant(tmp_path, files)) == set()


def test_a_symbol_is_not_promoted_to_a_module(tmp_path) -> None:
    """``from spectramr import cli`` is a symbol until a ``cli`` package exists.

    The candidate ``pkg.name`` is checked against the scanned tree, so the same
    statement is green without the package and red with it.
    """
    body = {"pipelines/planted.py": "from spectramr import cli\n"}
    assert _edges(_plant(tmp_path / "symbol", body)) == set()
    with_pkg = {**body, "cli/__init__.py": ""}
    assert _edges(_plant(tmp_path / "package", with_pkg)) == {
        ("spectramr/pipelines/planted.py", "spectramr.cli")
    }


def test_relative_imports_resolve_against_the_file_package(tmp_path) -> None:
    """``__init__.py`` is its own package, the same one its sibling modules share.

    Taking the parent of ``__init__``'s module name instead puts it one level too
    high, and four dots then climb past the root and resolve to nothing.
    """
    stmt = "from .... import infrastructure\n"
    tree = {
        **_DATA_TREE,
        "config/schemas/data/__init__.py": stmt,
        _CONFIG_PLANT: stmt,
        "infrastructure/__init__.py": "",
    }
    assert _edges(_plant(tmp_path, tree)) == {
        ("spectramr/config/schemas/data/__init__.py", "spectramr.infrastructure"),
        (f"spectramr/{_CONFIG_PLANT}", "spectramr.infrastructure"),
    }


def test_dots_past_the_root_resolve_to_nothing(tmp_path) -> None:
    files = {**_DATA_TREE, _CONFIG_PLANT: "from ......data import splits\n"}
    assert _edges(_plant(tmp_path, files)) == set()


# Mutations on the fix itself: switch one mechanism off and its shapes go through.
_MECHANISM_SHAPES = {
    "relative": ["relative_module", "relative_bare_package", "relative_function_local"],
    "module_index": ["from_root_import_package", "from_root_import_package_aliased"],
    "dynamic": [
        "importlib_attribute",
        "importlib_aliased_module",
        "import_module_from_import",
        "import_module_aliased_function",
        "dunder_import",
        "importlib_in_lambda",
        "importlib_in_comprehension",
    ],
}


def _disable(monkeypatch, mechanism: str) -> None:
    if mechanism == "relative":
        monkeypatch.setattr(det, "_package_of", lambda *_: None)
    elif mechanism == "module_index":
        monkeypatch.setattr(det, "_module_index", lambda *_: frozenset())
    else:
        monkeypatch.setattr(det, "_DYNAMIC_IMPORTERS", frozenset())


@pytest.mark.parametrize(
    "mechanism,shape", [(m, s) for m, shapes in _MECHANISM_SHAPES.items() for s in shapes]
)
def test_disabling_the_mechanism_misses_its_shape(tmp_path, monkeypatch, mechanism, shape):
    _disable(monkeypatch, mechanism)
    files = {**_DATA_TREE, _CONFIG_PLANT: CONFIG_DATA_SHAPES[shape]}
    assert _edges(_plant(tmp_path, files)) == set()


@pytest.mark.parametrize("call", ["importlib.import_module", "__import__"])
def test_detects_dynamic_nonpackage_import(tmp_path, call: str) -> None:
    """The dynamic-import collector is shared, so the non-wheel rule sees it too."""
    body = f"import importlib\nm = {call}('tools.some_module')\n"
    found = _scan_np(_plant(tmp_path, {"cli/planted.py": body}))
    assert found == {("spectramr/cli/planted.py", "tools.some_module")}


# ---------------------------------------------------------------------------
# core -> data and domain -> data, every import shape. Each plant sits three
# packages deep, so the four-dot relative shapes above reach the spectramr root.
# ---------------------------------------------------------------------------

_LOWER_PLANTS = {
    "core": "core/metrics/meta_evaluation/planted.py",
    "domain": "domain/entities/data/planted.py",
}


@pytest.mark.parametrize("shape", list(CONFIG_DATA_SHAPES))
@pytest.mark.parametrize("layer", list(_LOWER_PLANTS))
def test_detects_core_and_domain_to_data_in_every_shape(tmp_path, layer: str, shape: str) -> None:
    rel = _LOWER_PLANTS[layer]
    found = _edges(_plant(tmp_path, {**_DATA_TREE, rel: CONFIG_DATA_SHAPES[shape]}))
    assert (f"spectramr/{rel}", "spectramr.data") in found, (
        f"{shape}: {layer} -> data NOT detected; found={found}"
    )


@pytest.mark.parametrize("shape", list(CONFIG_DATA_SHAPES))
@pytest.mark.parametrize("layer", list(_LOWER_PLANTS))
def test_dropping_core_or_domain_to_data_lets_every_shape_through(
    tmp_path, monkeypatch, layer: str, shape: str
) -> None:
    key = f"spectramr.{layer}"
    table = dict(det.LAYER_FORBIDDEN)
    table[key] = [f for f in table[key] if f != "spectramr.data"]
    monkeypatch.setattr(det, "LAYER_FORBIDDEN", table)
    rel = _LOWER_PLANTS[layer]
    assert _edges(_plant(tmp_path, {**_DATA_TREE, rel: CONFIG_DATA_SHAPES[shape]})) == set()


# Legal imports whose names start with "data": the seam data/ binds into, real core
# modules, and the real domain/entities/data/ package reached relatively.
LOWER_DATA_ALLOWED = {
    "core_seam": ("core", "from spectramr.core.dataset_type_names import thing\n"),
    "core_data_rank": ("core", "import spectramr.core.data_rank\n"),
    "core_dataloader_workers": (
        "core",
        "import importlib\nm = importlib.import_module('spectramr.core.dataloader_workers')\n",
    ),
    "domain_seam": ("domain", "from spectramr.core.dataset_type_names import thing\n"),
    "domain_entities_data_relative": ("domain", "from . import dataset_registry\n"),
    "domain_entities_data_parent": ("domain", "from .. import data\n"),
}


@pytest.mark.parametrize("case", list(LOWER_DATA_ALLOWED))
def test_legal_core_and_domain_data_lookalikes_stay_green(tmp_path, case: str) -> None:
    layer, body = LOWER_DATA_ALLOWED[case]
    files = {
        **_DATA_TREE,
        "core/dataset_type_names.py": "",
        "core/data_rank.py": "",
        "core/dataloader_workers.py": "",
        "domain/entities/data/dataset_registry.py": "",
        _LOWER_PLANTS[layer]: body,
    }
    assert _edges(_plant(tmp_path, files)) == set()

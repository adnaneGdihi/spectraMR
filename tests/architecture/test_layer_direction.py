"""
TASK III.2 – Layer-direction fitness function.

Enforces CLAUDE.md "Architecture (load-bearing)" inward-only dep rule:

    cli/ → pipelines/ → application/ → infrastructure/ → models/, domain/ → core/, config/

Lower layers must never import from higher ones.  Also: nothing under
src/spectramr/ may import from a repo-root tree that is not in the wheel
(``scripts``, ``tools``, ``scratch``, ``runners``, ``tests``) -- see
``NONPACKAGE_ROOTS``.

Gate test (fast, always runs):
    Collect violations, subtract the pre-existing allowlist from
    ``_known_violations.json``, fail if any NEW violations exist.

Cleanup tracker (slow, opt-in with -m slow):
    Fails as long as known violations remain (debt tracker).
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import json
import re
from pathlib import Path

import pytest

from ._fitness_lib import parse_file, read_source, src_files

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent
SRC_ROOT = REPO_ROOT / "src" / "spectramr"
VIOLATIONS_FILE = Path(__file__).parent / "_known_violations.json"

# Repo-root trees that are NOT part of the installed distribution
# (``pyproject.toml`` ships ``packages = ["src/spectramr"]`` and nothing else), so
# an import of one from ``src/`` is broken for every wheel install.  A literal
# set, deliberately, rather than one derived from ``ls REPO_ROOT``: the
# ``public`` branch excludes several of these directories, and a disk-derived
# rule would enforce a different policy per checkout.  Each name is justified:
#
#   scripts   non-negotiable 5, verbatim: "src/ never imports from scripts/"
#   scratch   CLAUDE.md repository map: "not production surface"
#   runners   CLAUDE.md repository map: "not production surface"
#   tools     repo-root dev tree, absent from ``packages``
#   tests     test code is never a production dependency
#
# Matching is on the FIRST dotted segment only, so the in-package
# ``spectramr.tools`` package is untouched -- there is a negative control for
# exactly that in tests/unit/architecture/test_layer_direction_detector.py.
NONPACKAGE_ROOTS: frozenset[str] = frozenset({"scripts", "scratch", "runners", "tools", "tests"})

# ---------------------------------------------------------------------------
# Layer rules
# ---------------------------------------------------------------------------

# Maps a module-prefix to the set of prefixes it is FORBIDDEN from importing.
# Ordered by specificity — more-specific layers first.
LAYER_FORBIDDEN: dict[str, list[str]] = {
    # core/ and domain/ sit below data/; data/ binds into them through seams such
    # as core/dataset_type_names.py, never the reverse.
    "spectramr.core": [
        "spectramr.data",
        "spectramr.infrastructure",
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    "spectramr.config": [
        "spectramr.data",
        "spectramr.infrastructure",
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    "spectramr.domain": [
        "spectramr.data",
        "spectramr.infrastructure",
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    # models/ is allowed to reach infrastructure but NOT application/pipelines/cli
    "spectramr.models": [
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    # data/ sits logically between domain and infrastructure; it may not reach
    # up into infrastructure, except the physics SSOT (see LAYER_EXEMPT below).
    "spectramr.data": [
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
        "spectramr.infrastructure",
    ],
    # --- outer layers -------------------------------------------------------
    # Elected sole owner of import direction (#1398).  These three keys mirror
    # the ``emit`` blocks deleted from scripts/ci/check_layering.sh: every grep
    # there was anchored at ``^``, so a function-local import was structurally
    # invisible to it.  Both violations this table records are at col 8.
    "spectramr.infrastructure": [
        # infrastructure -> application closes a hole NEITHER checker had:
        # the shell only ever tested infrastructure -> pipelines|cli.  Measured
        # 0 violations across src/spectramr/ on 2026-08-22, so it lands as a pure
        # ratchet with no baselined debt.
        "spectramr.application",
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    "spectramr.application": [
        "spectramr.pipelines",
        "spectramr.cli",
    ],
    "spectramr.pipelines": [
        "spectramr.cli",
    ],
}

#: Carve-outs from a forbidden prefix, by source layer. ``infrastructure.physics``
#: is the physics SSOT (``.claude/rules/physics.md``); a data transform that
#: simulates noise, estimates coil maps or applies a forward operator needs it,
#: and no port for it exists. The rest of ``infrastructure`` stays forbidden.
#: ``core``/``domain`` get only ``fft_ops``, the centred-FFT owner that rule 2 makes
#: every k-space transform go through; their other physics imports stay debt.
LAYER_EXEMPT: dict[str, list[str]] = {
    "spectramr.data": ["spectramr.infrastructure.physics"],
    "spectramr.core": ["spectramr.infrastructure.physics.fft_ops"],
    "spectramr.domain": ["spectramr.infrastructure.physics.fft_ops"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _file_layer(py_file: Path, src_root: Path = SRC_ROOT) -> str | None:
    """Return the layer prefix for a .py file, or None if not in a tracked layer.

    ``src_root`` is a parameter so the detector can be pointed at a planted tree
    (non-negotiable 15): a gate nobody has watched fail is not a gate, and this
    one cannot be watched fail while its scan root is a module constant.
    """
    rel = str(py_file.relative_to(src_root.parent))
    mod = rel.replace("/", ".").removesuffix(".py")
    for layer in LAYER_FORBIDDEN:
        if mod == layer or mod.startswith(layer + "."):
            return layer
    return None


def _module_name(py_file: Path, src_root: Path) -> str:
    """Dotted name of a file under ``src_root`` (``pkg/__init__.py`` -> ``pkg``)."""
    mod = str(py_file.relative_to(src_root.parent)).replace("/", ".").removesuffix(".py")
    return mod.removesuffix(".__init__")


def _package_of(py_file: Path, src_root: Path) -> str:
    """The package a relative import in ``py_file`` resolves against."""
    mod = _module_name(py_file, src_root)
    return mod if py_file.name == "__init__.py" else mod.rpartition(".")[0]


def _module_index(py_files: list[Path], src_root: Path) -> frozenset[str]:
    """Every module and package dotted name, built once from the scan's own file list."""
    names: set[str] = set()
    for py_file in py_files:
        mod = _module_name(py_file, src_root)
        while mod:
            names.add(mod)
            mod = mod.rpartition(".")[0]
    return frozenset(names)


def _resolve_relative(name: str, level: int, package: str) -> str | None:
    """``importlib.util.resolve_name``, with None when the dots climb past the root."""
    try:
        return importlib.util.resolve_name("." * level + name, package)
    except ImportError:
        return None


_DYNAMIC_IMPORTERS = frozenset({"import_module", "__import__"})


def _importer_aliases(nodes: list[ast.AST]) -> dict[str, str]:
    """Local name -> importer, including ``from importlib import import_module as X``."""
    aliases = {name: name for name in _DYNAMIC_IMPORTERS}
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module == "importlib" and not node.level:
            aliases.update(
                (a.asname, a.name) for a in node.names if a.asname and a.name in _DYNAMIC_IMPORTERS
            )
    return aliases


def _dynamic_import(
    node: ast.Call, package: str | None, aliases: dict[str, str] | None = None
) -> str | None:
    """Target of ``importlib.import_module("<literal>")`` / ``__import__("<literal>")``."""
    aliases = {n: n for n in _DYNAMIC_IMPORTERS} if aliases is None else aliases
    func = node.func
    local = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    called = aliases.get(local) if isinstance(local, str) else None
    if called is None or not node.args:
        return None
    arg = node.args[0]
    # A non-literal name (variable, f-string, concatenation) is undecidable statically.
    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return None
    name = arg.value
    if not name.startswith("."):
        return name
    if called != "import_module":
        return None
    pkg_node = node.args[1] if len(node.args) > 1 else None
    pkg_node = next((k.value for k in node.keywords if k.arg == "package"), pkg_node)
    if isinstance(pkg_node, ast.Constant) and isinstance(pkg_node.value, str):
        anchor: str | None = pkg_node.value
    elif isinstance(pkg_node, ast.Name) and pkg_node.id == "__package__":
        anchor = package
    else:
        anchor = None
    if anchor is None:
        return None
    level = len(name) - len(name.lstrip("."))
    return _resolve_relative(name[level:], level, anchor)


def _collect_imports(
    tree: ast.AST,
    *,
    absolute_only: bool = False,
    package: str | None = None,
    modules: frozenset[str] = frozenset(),
) -> list[str]:
    """Return all module names imported in an AST.

    ``ast.ImportFrom.module`` drops the leading dots, so ``from .tools import x``
    yields the bare name ``"tools"`` -- indistinguishable from the repo-root tree
    of the same name.  ``absolute_only`` skips ``level > 0`` nodes for callers
    that match on a first segment; a relative import cannot resolve outside the
    package by construction, so this cannot hide a real violation.

    With ``package`` (the importing file's package) a relative import is resolved
    to its absolute name instead, and ``from pkg import name`` also yields
    ``pkg.name`` when that is a module or package in ``modules`` -- so
    ``from spectramr import data`` counts as importing ``spectramr.data`` without
    turning every imported symbol into a module.  Literal
    ``importlib.import_module`` / ``__import__`` targets are collected too.
    """
    names: list[str] = []
    nodes = list(ast.walk(tree))
    aliases = _importer_aliases(nodes)
    for node in nodes:
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level and package is not None:
                base = _resolve_relative(node.module or "", node.level, package)
            elif absolute_only and node.level:
                continue
            else:
                base = node.module
            if not base:
                continue
            names.append(base)
            candidates = (f"{base}.{alias.name}" for alias in node.names)
            names.extend(c for c in candidates if c in modules)
        elif isinstance(node, ast.Call):
            target = _dynamic_import(node, package, aliases)
            if target:
                names.append(target)
    return names


def _scan_violations(
    src_root: Path = SRC_ROOT, py_files: list[Path] | None = None
) -> list[dict[str, str]]:
    """Walk ``src_root`` and return all layer-direction violations found."""
    violations: list[dict[str, str]] = []
    py_files = src_files(src_root) if py_files is None else py_files
    modules = _module_index(py_files, src_root)
    for py_file in py_files:
        layer = _file_layer(py_file, src_root)
        if layer is None:
            continue
        forbidden = LAYER_FORBIDDEN[layer]
        exempt = LAYER_EXEMPT.get(layer, [])
        try:
            tree = parse_file(py_file)
        except SyntaxError:
            continue
        package = _package_of(py_file, src_root)
        for imp in dict.fromkeys(_collect_imports(tree, package=package, modules=modules)):
            if any(imp == e or imp.startswith(e + ".") for e in exempt):
                continue
            for f in forbidden:
                if imp == f or imp.startswith(f + "."):
                    violations.append(
                        {
                            "file": str(py_file.relative_to(src_root.parent)),
                            "layer": layer,
                            "import": imp,
                            "forbidden_layer": f,
                        }
                    )
    return violations


def _scan_nonpackage_imports(
    src_root: Path = SRC_ROOT, py_files: list[Path] | None = None
) -> list[dict[str, str]]:
    """Return files under ``src_root`` importing a repo tree outside the wheel.

    ``src_root`` is a parameter for the same reason ``_file_layer`` takes one
    (non-negotiable 15): a detector whose scan root is a module constant cannot
    be pointed at a planted tree, and so can never be watched fail.  This one
    had recorded zero violations since it was written while two real ones sat
    at ``cli/app.py`` col 8 -- it only ever looked for the name ``scripts``.
    """
    violations: list[dict[str, str]] = []
    pattern = re.compile(r"\b(" + "|".join(sorted(NONPACKAGE_ROOTS)) + r")\b")
    for py_file in src_files(src_root) if py_files is None else py_files:
        try:
            source = read_source(py_file)
        except OSError:
            continue
        if not pattern.search(source):
            continue
        try:
            tree = parse_file(py_file)
        except SyntaxError:
            continue
        for imp in _collect_imports(tree, absolute_only=True):
            root = imp.split(".")[0]
            if root in NONPACKAGE_ROOTS:
                violations.append(
                    {
                        "file": str(py_file.relative_to(src_root.parent)),
                        "import": imp,
                        "root": root,
                    }
                )
    return violations


@functools.cache
def _real_tree_scan() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Both scans of the real tree, once per session: the three tests below share them."""
    py_files = src_files(SRC_ROOT)
    return _scan_violations(SRC_ROOT, py_files), _scan_nonpackage_imports(SRC_ROOT, py_files)


# Every top-level key the allowlist file is allowed to carry.  ``.get(key, [])``
# turns a typo into an empty allowlist, which reddens the gate rather than
# silencing it -- loud, but it names the wrong thing.  Reject the unknown key
# instead, so a half-applied rename says what actually happened.
_ALLOWLIST_KEYS = frozenset(
    {
        "_comment",
        "layer_direction",
        "nonpackage_imports",
        "data_io",
        "training_loop",
        "stray_prints",
        "raw_torch_fft",
        "data_layer_io",
    }
)


def _load_allowlist() -> tuple[list[dict], list[dict]]:
    """Return (layer_known, nonpackage_known) from _known_violations.json."""
    if not VIOLATIONS_FILE.exists():
        return [], []
    data = json.loads(VIOLATIONS_FILE.read_text())
    unknown = sorted(set(data) - _ALLOWLIST_KEYS)
    if unknown:
        raise AssertionError(
            f"{VIOLATIONS_FILE.name} carries unrecognised top-level key(s) "
            f"{unknown}; add them to _ALLOWLIST_KEYS or fix the spelling. "
            "An unread key is an allowlist entry that exempts nothing."
        )
    return data.get("layer_direction", []), data.get("nonpackage_imports", [])


def _violation_key(v: dict) -> tuple[str, ...]:
    return (v["file"], v.get("layer", ""), v["import"])


def _new_only(found: list[dict], known: list[dict]) -> list[dict]:
    """Return violations that are NOT in the known set."""
    known_keys = {_violation_key(k) for k in known}
    return [v for v in found if _violation_key(v) not in known_keys]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_no_new_layer_direction_violations() -> None:
    """Gate: fail on ANY violation not recorded in the known-violations allowlist.

    This test is fast (pure AST, no imports executed) and runs on every
    CI push.  To add a new violation to the allowlist, add it to
    tests/architecture/_known_violations.json and include a comment
    explaining why it can't be fixed immediately.
    """
    all_layer, all_nonpackage = _real_tree_scan()
    layer_known, nonpackage_known = _load_allowlist()

    new_layer = _new_only(all_layer, layer_known)
    new_nonpackage = _new_only(
        [{"file": v["file"], "import": v["import"], "layer": ""} for v in all_nonpackage],
        [{"file": v["file"], "import": v["import"], "layer": ""} for v in nonpackage_known],
    )

    messages: list[str] = []
    if new_layer:
        messages.append("NEW layer-direction violations (not in _known_violations.json):")
        for v in new_layer:
            messages.append(f"  {v['file']}  [{v['layer']}] imports {v['import']}")
    if new_nonpackage:
        messages.append(
            "NEW imports of a non-wheel repo tree from src/spectramr/ "
            "(not in _known_violations.json). These break every wheel install:"
        )
        for v in new_nonpackage:
            messages.append(f"  {v['file']} imports {v['import']}")

    assert not messages, "\n".join(messages)


@pytest.mark.architecture
def test_layer_allowlist_has_no_stale_entries() -> None:
    """Hard gate: every recorded exemption must still describe a real import.

    A stale entry (deleted file, removed import) makes the allowlist lie about
    the codebase and silently re-exempts the path if the import comes back.
    Actionable today, so unlike the debt report below this stays a hard failure
    (#629).
    """
    all_layer, all_nonpackage = _real_tree_scan()
    found_layer = {_violation_key(v) for v in all_layer}
    found_nonpackage = {(v["file"], v["import"]) for v in all_nonpackage}
    layer_known, nonpackage_known = _load_allowlist()

    stale_layer = [v for v in layer_known if _violation_key(v) not in found_layer]
    stale_nonpackage = [
        v for v in nonpackage_known if (v["file"], v["import"]) not in found_nonpackage
    ]

    messages: list[str] = []
    if stale_layer:
        messages.append(
            f"{len(stale_layer)} stale layer_direction entries in "
            "_known_violations.json (import no longer present — remove them):"
        )
        messages += [f"  {v['file']} imports {v['import']}" for v in stale_layer]
    if stale_nonpackage:
        messages.append(
            f"{len(stale_nonpackage)} stale nonpackage_imports entries in "
            "_known_violations.json (import no longer present — remove them):"
        )
        messages += [f"  {v['file']} imports {v['import']}" for v in stale_nonpackage]

    assert not messages, "\n".join(messages)


@pytest.mark.architecture
@pytest.mark.slow
@pytest.mark.debt_tracker
@pytest.mark.xfail(
    strict=False,
    reason="Debt report: red until every recorded layer-direction violation is "
    "fixed. XPASS means the allowlist can be cleared — delete this marker.",
)
def test_no_known_layer_violations_remain() -> None:
    """Debt report: how many recorded layer-direction violations are left.

    Run ``pytest -m debt_tracker -rx`` to read them. An XPASS means the
    _known_violations.json allowlist can be cleared.
    """
    all_layer, all_nonpackage = _real_tree_scan()
    layer_known, nonpackage_known = _load_allowlist()

    still_present = [
        v for v in layer_known if any(_violation_key(v) == _violation_key(f) for f in all_layer)
    ]
    nonpackage_still = [
        v
        for v in nonpackage_known
        if any(v["file"] == f["file"] and v["import"] == f["import"] for f in all_nonpackage)
    ]

    messages: list[str] = []
    if still_present:
        messages.append(
            f"{len(still_present)} known layer violations still present "
            "(remove from _known_violations.json once fixed):"
        )
        for v in still_present:
            messages.append(f"  {v['file']}  [{v['layer']}] imports {v['import']}")
    if nonpackage_still:
        messages.append(f"{len(nonpackage_still)} known non-wheel-tree imports still present:")
        for v in nonpackage_still:
            messages.append(f"  {v['file']} imports {v['import']}")

    assert not messages, "\n".join(messages)

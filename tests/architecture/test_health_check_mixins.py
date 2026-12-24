"""The ConfigHealthChecker mixins compose without shadowing each other (split 3a).

``ConfigHealthChecker`` is the composition of base-less mixin classes, one per theme module
under ``infrastructure/validation/config_health/``. Python resolves a name defined twice
silently by the order of the bases, so a helper copied into a second mixin would make the
one the MRO reaches second dead code and nothing would fail. This file owns that rule: a
name is defined by exactly one class of the composition, every class that defines a check
is composed, a mixin has no bases, and nothing in the package names the composed class
except its own module (a mixin that did would import the class it is a base of).

Each helper is pure, so each test below is paired with a planted violation that must turn
it red (CLAUDE.md #15).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import pkgutil
import subprocess
import sys
import types
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = REPO_ROOT / "src/spectramr/infrastructure/validation/config_health"
PACKAGE = "spectramr.infrastructure.validation.config_health"
SHIM = "spectramr.infrastructure.validation.config_health_checker"
LEDGER = REPO_ROOT / "scripts/ci/health_check_names.txt"

pytestmark = pytest.mark.architecture


def name_collisions(classes: Sequence[type]) -> dict[str, list[str]]:
    """Names defined by more than one class; a dunder counts only when its value is a function
    (3.13 adds ``__static_attributes__``/``__firstlineno__`` to every class dict)."""
    owners: dict[str, list[str]] = defaultdict(list)
    for cls in classes:
        for name, value in vars(cls).items():
            if name.startswith("__") and name.endswith("__") and not inspect.isfunction(value):
                continue
            owners[name].append(cls.__qualname__)
    return {n: sorted(c) for n, c in owners.items() if len(c) > 1}


def unlisted_check_classes(modules: Iterable[types.ModuleType], composed: type) -> list[str]:
    """Classes defined in ``modules`` that define ``check_*`` but are not in ``composed.__mro__``."""
    return sorted(
        f"{m.__name__}.{c.__name__}"
        for m in modules
        for c in vars(m).values()
        if inspect.isclass(c)
        and c.__module__ == m.__name__
        and c not in composed.__mro__
        and any(n.startswith("check_") for n in vars(c))
    )


def based_mixins(composed: type) -> list[str]:
    """Bases of ``composed`` whose own ``__bases__`` is not ``(object,)``: depth would pass 1."""
    return sorted(
        b.__name__ for b in composed.__bases__ if b is not object and b.__bases__ != (object,)
    )


def mixins_defining_init(composed: type) -> list[str]:
    """Bases of ``composed`` that define ``__init__``: construction belongs to the composed class."""
    return sorted(
        b.__name__ for b in composed.__bases__ if "__init__" in vars(b) and b is not object
    )


def foreign_relative_imports(sources: dict[str, str]) -> list[str]:
    """``file:line`` of each relative import whose target is not a sibling module of the package.

    A ``from .x import y`` moved verbatim from ``validation/`` into ``config_health/`` resolves
    one package deeper and fails only when its (often function-local) statement runs.
    """
    siblings = {Path(name).stem for name in sources}
    return [
        f"{name}:{node.lineno}"
        for name, text in sorted(sources.items())
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.ImportFrom)
        and node.level > 0
        and not (node.level == 1 and node.module in siblings)
    ]


def back_references(sources: dict[str, str]) -> list[str]:
    """``file:line`` of every use of the name ``ConfigHealthChecker`` outside ``checker.py``."""
    return [
        f"{name}:{node.lineno}"
        for name, text in sorted(sources.items())
        if Path(name).name != "checker.py"
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Name) and node.id == "ConfigHealthChecker"
    ]


def _onerror(name: str) -> None:
    if not isinstance(sys.exc_info()[1], ImportError):
        raise
    raise ImportError(f"cannot import {name}")


def package_modules() -> list[types.ModuleType]:
    """The shim and every module of the package (which does not exist before split 3a-1)."""
    mods = [importlib.import_module(SHIM)]
    if importlib.util.find_spec(PACKAGE) is None:
        return mods
    pkg = importlib.import_module(PACKAGE)
    for info in pkgutil.walk_packages(pkg.__path__, f"{PACKAGE}.", onerror=_onerror):
        mods.append(importlib.import_module(info.name))
    return mods


def _composed() -> type:
    return importlib.import_module(SHIM).ConfigHealthChecker


def _synthetic(name: str, **attrs: object) -> type:
    return type(name, (), attrs)


def test_no_two_bases_define_the_same_name() -> None:
    composed = _composed()
    assert name_collisions([composed, *composed.__bases__]) == {}


def test_a_shared_helper_name_is_a_collision() -> None:
    a = _synthetic("A", _helper=lambda self: 1)
    b = _synthetic("B", _helper=lambda self: 2)
    assert name_collisions([a, b]) == {"_helper": ["A", "B"]}


def test_a_mixin_redefining_run_all_checks_is_a_collision() -> None:
    body = _synthetic("Checker", run_all_checks=lambda self, config: None)
    mixin = _synthetic("Mixin", run_all_checks=lambda self, config: None)
    assert set(name_collisions([body, mixin])) == {"run_all_checks"}


def test_two_mixins_each_defining_init_is_a_collision() -> None:
    a = _synthetic("A", __init__=lambda self: None)
    b = _synthetic("B", __init__=lambda self: None)
    assert set(name_collisions([a, b])) == {"__init__"}


def test_class_bookkeeping_dunders_are_not_collisions() -> None:
    assert name_collisions([_synthetic("A"), _synthetic("B")]) == {}


def test_every_check_class_is_composed() -> None:
    assert unlisted_check_classes(package_modules(), _composed()) == []


def test_a_check_class_left_out_of_the_bases_is_reported() -> None:
    mod = types.ModuleType("planted")
    left_out = type("LeftOut", (), {"check_x": lambda self: None, "__module__": "planted"})
    mod.LeftOut = left_out  # type: ignore[attr-defined]
    composed = type("Composed", (), {})
    assert unlisted_check_classes([mod], composed) == ["planted.LeftOut"]
    assert unlisted_check_classes([mod], type("Composed", (left_out,), {})) == []


def test_mixins_have_no_bases() -> None:
    assert based_mixins(_composed()) == []


def test_a_mixin_subclassing_another_mixin_is_reported() -> None:
    inner = _synthetic("Inner")
    outer = type("Outer", (inner,), {})
    assert based_mixins(type("Composed", (outer, inner), {})) == ["Outer"]


def test_no_mixin_names_the_composed_class() -> None:
    sources = (
        {str(p): p.read_text(encoding="utf-8") for p in sorted(PACKAGE_DIR.glob("*.py"))}
        if PACKAGE_DIR.is_dir()
        else {}
    )
    assert back_references(sources) == []


def test_a_mixin_reading_the_composed_class_is_reported() -> None:
    planted = {"config_health/masks.py": "x = ConfigHealthChecker._X\n"}
    assert back_references(planted) == ["config_health/masks.py:1"]
    assert back_references({"config_health/checker.py": "class ConfigHealthChecker: ...\n"}) == []


def test_run_all_checks_lives_in_the_class_dict() -> None:
    assert "run_all_checks" in vars(_composed())


def test_cold_import_reaches_every_check() -> None:
    code = (
        f"import {SHIM} as m;"
        "print(sum(1 for n in dir(m.ConfigHealthChecker) if n.startswith('check_')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO_ROOT
    )
    ledger_methods = [
        ln for ln in LEDGER.read_text(encoding="utf-8").splitlines() if ln.startswith("check_")
    ]
    assert int(out.stdout.strip()) == len(ledger_methods)


def test_the_shim_re_exports_its_public_surface() -> None:
    shim = importlib.import_module(SHIM)
    assert all(hasattr(shim, n) for n in shim.__all__)
    assert {"ConfigHealthChecker", "HealthCheckResult", "FATAL_HEALTH_CHECKS"} <= set(shim.__all__)


def test_the_package_logger_keeps_the_shim_name() -> None:
    # caplog filters and downstream log routing key on this exact name.
    results = importlib.import_module(f"{PACKAGE}.results")
    assert results.logger.name == SHIM


def test_mixins_carry_no_init() -> None:
    assert mixins_defining_init(_composed()) == []


def test_a_mixin_with_an_init_is_reported() -> None:
    mixin = _synthetic("Mixin", __init__=lambda self: None)
    assert mixins_defining_init(type("Composed", (mixin,), {})) == ["Mixin"]


def _package_sources() -> dict[str, str]:
    return {str(p): p.read_text(encoding="utf-8") for p in sorted(PACKAGE_DIR.glob("*.py"))}


def test_every_relative_import_in_the_package_names_a_sibling() -> None:
    assert foreign_relative_imports(_package_sources()) == []


def test_a_relative_import_of_a_module_outside_the_package_is_reported() -> None:
    planted = {
        "config_health/data_contract.py": "def f():\n    from .spec_card import x\n",
        "config_health/spec_other.py": "from . import y\n",
        "config_health/checker.py": "from .data_contract import X\n",
    }
    assert foreign_relative_imports(planted) == [
        "config_health/data_contract.py:2",
        "config_health/spec_other.py:1",
    ]

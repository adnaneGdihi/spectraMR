"""Every ``physics/digital_twin`` module imports cold, in any order, without the degradations cycle."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

PKG = "spectramr.infrastructure.physics.digital_twin"
LEAVES = (
    "fiducials",
    "fields",
    "undersampling",
    "kspace_phase",
    "rf_interference",
    "image_geometry",
    "magic_angle",
    "motion",
    "levels",
    "grid",
    "receiver_noise",
)
UPPER = (
    "severity",
    "realised_levels",
    "registry_axes",
    "stages_embed",
    "stages_image",
    "stages_kspace",
    "forward_pass",
    "simulator",
)
ORDERS = (
    "spectramr.infrastructure.physics.degradations",
    "spectramr.infrastructure.physics",
    "spectramr.infrastructure.physics.digital_twin.simulator",
    "spectramr.data.plane.project.realistic_degradations",
)


def _cold(module: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )


def _exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.parametrize("name", LEAVES + UPPER)
def test_each_module_imports_cold(name: str) -> None:
    if not _exists(f"{PKG}.{name}"):
        pytest.skip(f"{name} has not landed yet")
    done = _cold(f"{PKG}.{name}")
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("first", ORDERS)
def test_the_twin_and_the_degradations_package_import_in_either_order(first: str) -> None:
    if not _exists(first):
        pytest.skip(f"{first} does not exist")
    done = _cold(first)
    assert done.returncode == 0, done.stderr[-2000:]


def _imports_the_cycle(source: str) -> list[str]:
    """Module-level imports of the cycle; a function-local import is a deliberate patch seam."""
    import ast

    banned = (".physics.degradations", ".digital_twin.simulator", ".physics.digital_twin_simulator")
    tree = ast.parse(source)
    top = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    top += [m for n in tree.body if isinstance(n, ast.If) for m in n.body]
    mods = [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    return [m for m in mods if any(m.endswith(b) or f"{b}." in m for b in banned)]


@pytest.mark.parametrize("name", LEAVES)
def test_a_leaf_never_imports_the_degradations_package_or_the_simulator(name: str) -> None:
    from pathlib import Path

    spec = importlib.util.find_spec(f"{PKG}.{name}") if _exists(PKG) else None
    if spec is None or spec.origin is None:
        pytest.skip(f"{name} has not landed yet")
    assert _imports_the_cycle(Path(spec.origin).read_text()) == []


def test_the_leaf_import_detector_can_fail() -> None:
    assert _imports_the_cycle(
        "from spectramr.infrastructure.physics.degradations.registry import x"
    )
    assert _imports_the_cycle("import spectramr.infrastructure.physics.degradations")
    assert not _imports_the_cycle(
        "def f():\n    import spectramr.infrastructure.physics.degradations"
    )
    assert _imports_the_cycle(
        "from spectramr.infrastructure.physics.digital_twin.simulator import C"
    )
    assert not _imports_the_cycle("from spectramr.infrastructure.physics.fft_ops import fft2c")


def _stray_relative_imports(source: str, siblings: set[str]) -> list[str]:
    import ast

    return [
        f"line {n.lineno}"
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.ImportFrom)
        and n.level > 0
        and not (n.level == 1 and (n.module or "").split(".")[0] in siblings)
    ]


def test_relative_imports_in_the_package_only_target_siblings() -> None:
    from pathlib import Path

    spec = importlib.util.find_spec(PKG)
    assert spec is not None and spec.submodule_search_locations
    files = sorted(Path(next(iter(spec.submodule_search_locations))).glob("*.py"))
    siblings = {p.stem for p in files}
    stray = {p.name: _stray_relative_imports(p.read_text(), siblings) for p in files}
    assert not {k: v for k, v in stray.items() if v}


def test_the_relative_import_detector_can_fail() -> None:
    assert _stray_relative_imports("def f():\n    from .x import y\n", {"fields"})
    assert _stray_relative_imports("from ..registry import z\n", {"fields"})
    assert not _stray_relative_imports("from .fields import z\n", {"fields"})

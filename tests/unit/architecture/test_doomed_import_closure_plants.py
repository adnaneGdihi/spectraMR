"""Planted violations for the doomed-import gate: one per import shape, plus the ratchet moves."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture import _fitness_lib as lib
from tests.architecture._doomed_imports import scan

_MODS = (
    "data/backend.py",
    "data/volumes/__init__.py",
    "data/volumes/data.py",
    "data/transforms/__init__.py",
    "data/transforms/foo.py",
    "data/datasets/__init__.py",
    "data/datasets/slice_dataset.py",
    "data/patches/__init__.py",
    "data/builders/__init__.py",
    "data/builders/torchio_queue_builder.py",
    "data/builders/torchio_subject_builder.py",
    "data/builders/queue_config.py",
    "data/plane/__init__.py",
    "data/__init__.py",
    "__init__.py",
)
S = "spectramr/infrastructure/planted.py"


def _tree(tmp_path: Path, rel: str, text: str) -> tuple[Path, Path]:
    root = tmp_path / "src" / "spectramr"
    for mod in _MODS:
        (root / mod).parent.mkdir(parents=True, exist_ok=True)
        (root / mod).touch()
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    target = tmp_path / "src" / rel if rel.startswith("spectramr") else tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return root, scripts


RED = {
    "from_import": (
        S,
        "from spectramr.data.transforms.foo import X\n",
        "spectramr.data.transforms.foo",
    ),
    "plain_import": (S, "import spectramr.data.volumes.data\n", "spectramr.data.volumes.data"),
    "aliased_package": (S, "from spectramr.data import volumes as tio\n", "spectramr.data.volumes"),
    "function_local": (
        S,
        "def f():\n    from spectramr.data.patches import q\n",
        "spectramr.data.patches",
    ),
    "import_module_literal": (
        S,
        "import importlib\nm = importlib.import_module('spectramr.data.datasets.slice_dataset')\n",
        "spectramr.data.datasets.slice_dataset",
    ),
    "relative_import": (
        "spectramr/data/builders/planted.py",
        "from ..transforms import foo\n",
        "spectramr.data.transforms.foo",
    ),
    "tio_name_from_backend": (
        S,
        "from spectramr.data.backend import tio\n",
        "spectramr.data.backend",
    ),
    "tio_attribute_via_backend": (
        S,
        "from spectramr.data import backend\nx = backend.tio.Subject\n",
        "spectramr.data.backend",
    ),
    "queue_builder_beside_survivors": (
        S,
        "def f():\n    from spectramr.data.builders import torchio_queue_builder\n",
        "spectramr.data.builders.torchio_queue_builder",
    ),
    "subject_builder_beside_survivors": (
        "spectramr/data/builders/planted.py",
        "from .torchio_subject_builder import _MESSAGE\n",
        "spectramr.data.builders.torchio_subject_builder",
    ),
    "scripts_tree": (
        "scripts/planted.py",
        "from spectramr.data.volumes import Subject\n",
        "spectramr.data.volumes",
    ),
}


@pytest.mark.parametrize("shape", sorted(RED))
def test_each_import_shape_is_reported(tmp_path, shape):
    rel, text, module = RED[shape]
    found = scan(*_tree(tmp_path, rel, text))
    assert any(f"-> {module} (1 imports)" in e for e in found), found


def test_two_statements_are_counted_as_two(tmp_path):
    text = "from spectramr.data.backend import tio\ndef f():\n    import spectramr.data.backend\n"
    found = scan(*_tree(tmp_path, S, text))
    assert any("spectramr.data.backend (2 imports)" in e for e in found), found


def test_a_surviving_import_of_the_plane_is_green(tmp_path):
    text = "from spectramr.data.plane import X\nfrom spectramr.data import plane\n"
    text += "from spectramr.data.builders.queue_config import X\n"
    assert scan(*_tree(tmp_path, S, text)) == set()


def test_an_import_inside_the_doomed_set_is_not_reported(tmp_path):
    text = "from spectramr.data.transforms.foo import X\n"
    assert scan(*_tree(tmp_path, "spectramr/data/volumes/planted.py", text)) == set()


def test_an_unparsable_file_is_reported_not_skipped(tmp_path):
    with pytest.raises(AssertionError, match="cannot be checked"):
        scan(*_tree(tmp_path, S, "def (:\n"))


def _baseline(tmp_path, monkeypatch, lines: str) -> None:
    monkeypatch.setattr(lib, "BASELINE_DIR", tmp_path)
    (tmp_path / "b.txt").write_text(lines, encoding="utf-8")


def test_a_new_importer_is_red(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, "src/a.py -> spectramr.data.backend  # 1 imports\n")
    assert lib.ratchet("b.txt", {"src/b.py -> spectramr.data.backend (1 imports)"})


def test_a_higher_count_is_red(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, "src/a.py -> spectramr.data.backend  # 1 imports\n")
    now = {"src/a.py -> spectramr.data.backend (2 imports)"}
    assert lib.grown_measurements(lib.load_baseline("b.txt"), now)


def test_a_vanished_import_is_stale(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, "src/a.py -> spectramr.data.backend  # 1 imports\n")
    assert lib.stale_entries("b.txt", set())


def test_regeneration_clamps_growth_to_the_recorded_count(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, "src/a.py -> spectramr.data.backend  # 1 imports\n")
    monkeypatch.setenv("SPECTRAMR_UPDATE_ARCH_BASELINE", "1")
    monkeypatch.delenv("SPECTRAMR_RAISE_ARCH_CEILING", raising=False)
    lib.ratchet("b.txt", {"src/a.py -> spectramr.data.backend (3 imports)"})
    assert "# 1 imports" in (tmp_path / "b.txt").read_text()

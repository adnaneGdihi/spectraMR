"""The reader roots both key scanners share: the package plus first-party plugin ``src/`` trees.

:func:`plant_reader_tree` is the planted tree the scanners' own tests run on, one leaf
per place a key can be named: the package, a plugin, a plugin's tests, ``tests/``,
a stamp-only module, ``experiments/``, the schema zone, and nowhere.
"""

from __future__ import annotations

from pathlib import Path

from spectramr.config.key_reader_roots import (
    REPO_ROOT,
    is_declaration,
    is_stamp_only,
    reader_source_roots,
)

#: Leaf -> whether a scanner must count it as read.
PLANTED = {
    "pkg_knob": True,
    "plugin_knob": True,
    "plugin_test_knob": False,
    "tests_knob": False,
    "experiments_knob": False,
    "stamp_knob": False,
    "dead_knob": False,
}


def plant_reader_tree(root: Path) -> Path:
    """A repo tree where each :data:`PLANTED` leaf is read only where its name says."""
    files = {
        "src/spectramr/config/schemas/block.py": "class Block:\n"
        + "".join(f"    {leaf}: int = 0\n" for leaf in PLANTED),
        "src/spectramr/reader.py": "def read(c):\n    return c.pkg_knob\n\n\nread(None)\n",
        "plugins/p/src/p/reader.py": "def take(c):\n    return c.plugin_knob\n\n\ntake(None)\n",
        "plugins/p/tests/test_reader.py": "def test(c):\n    return c.plugin_test_knob\n",
        "src/spectramr/data/builders/unread_knobs.py": "def stamp(c):\n    return c.stamp_knob\n\n\nstamp(None)\n",
        "tests/test_reader.py": "def test(c):\n    return c.tests_knob\n",
        "experiments/probe.py": "def probe(c):\n    return c.experiments_knob\n\n\nprobe(None)\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_the_roots_are_the_package_then_each_plugin_src(tmp_path: Path) -> None:
    root = plant_reader_tree(tmp_path)
    assert reader_source_roots(root) == (root / "src/spectramr", root / "plugins/p/src")
    assert reader_source_roots(root, include_plugins=False) == (root / "src/spectramr",)


def test_this_checkout_ships_its_baselines_plugin_as_a_reader() -> None:
    assert REPO_ROOT / "plugins/spectramr_baselines/src" in reader_source_roots()


def test_only_the_package_schema_zone_declares(tmp_path: Path) -> None:
    root = plant_reader_tree(tmp_path)
    assert is_declaration(root / "src/spectramr/config/schemas/block.py", root)
    assert not is_declaration(root / "src/spectramr/reader.py", root)
    assert not is_declaration(root / "plugins/p/src/p/reader.py", root)


def test_only_the_stamp_module_is_stamp_only(tmp_path: Path) -> None:
    root = plant_reader_tree(tmp_path)
    assert is_stamp_only(root / "src/spectramr/data/builders/unread_knobs.py", root)
    assert not is_stamp_only(root / "src/spectramr/reader.py", root)

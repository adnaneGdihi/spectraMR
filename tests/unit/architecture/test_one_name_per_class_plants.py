"""Planted violations for the source-text half of the one-name-per-class gate, and its ratchet.

``tests/architecture/test_one_name_per_class.py`` is trusted only for the shapes below:
each plant is a file written to ``tmp_path`` and scanned by the gate's own functions,
then compared against the committed baseline by the gate's own ratchet. The live half
(registries, factory buckets) is planted in ``test_one_name_per_class_live_plants.py``.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import pytest

_ARCH = Path(__file__).resolve().parents[3] / "tests" / "architecture"
BASELINE = _ARCH / "baselines" / "one_name_per_class.txt"
SRC = _ARCH.parents[1] / "src" / "spectramr"


def _load(name: str) -> ModuleType:
    """Import a gate helper by path, so the plants do not depend on collection order."""
    spec = importlib.util.spec_from_file_location(f"_plant_{name}", _ARCH / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


static = _load("_name_surfaces_static")
ratchet = _load("_name_ratchet")


def _write(root: Path, rel: str, source: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def _new_against_baseline(entries: set[str]) -> set[str]:
    return ratchet.check(BASELINE, entries, "unused", update=False)


# --------------------------------------------------------------------------- alias tables
ALIAS_SHAPES = {
    "module": 'MODEL_ALIASES = {"unet2": "unet"}\n',
    "annotated_classvar": """\
        class Registry:
            _ALIASES: dict[str, str] = {"unet2": "unet"}
        """,
    "function_local": """\
        def resolve(name):
            alias_map = {"unet2": "unet"}
            return alias_map.get(name, name)
        """,
}


@pytest.mark.parametrize("shape", sorted(ALIAS_SHAPES))
def test_new_alias_table_entry_turns_the_gate_red(tmp_path: Path, shape: str) -> None:
    _write(tmp_path, "src/spectramr/planted.py", ALIAS_SHAPES[shape])
    entries = static.scan_alias_tables(tmp_path / "src", tmp_path)
    spellings = {e for e in entries if e.startswith("alias ")}
    assert len(spellings) == 1 and "[unet2] -> 'unet'" in next(iter(spellings))
    assert _new_against_baseline(entries) == entries


def test_new_runtime_filled_alias_table_is_a_new_surface(tmp_path: Path) -> None:
    _write(tmp_path, "src/spectramr/planted.py", "_aliases = dict()\nOTHER_ALIASES = {}\n")
    entries = static.scan_alias_tables(tmp_path / "src", tmp_path)
    assert entries == {
        "alias_table src/spectramr/planted.py::_aliases",
        "alias_table src/spectramr/planted.py::OTHER_ALIASES",
    }
    assert _new_against_baseline(entries) == entries


def test_self_map_and_non_alias_tables_stay_green(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/spectramr/planted.py",
        'NAMES_ALIASES = {"unet": "unet"}\nREGISTRY = {"unet2": "unet"}\nalias = "x"\n',
    )
    entries = static.scan_alias_tables(tmp_path / "src", tmp_path)
    assert entries == {"alias_table src/spectramr/planted.py::NAMES_ALIASES"}


# --------------------------------------------------------------------------- name folds
FOLD_SHAPES = {
    "direct": ("def resolve(name):\n    return T[name.lower()]\n", "name.lower()"),
    "chained": (
        "def resolve(name):\n    return T[str(name).strip().lower()]\n",
        "str(name).strip().lower()",
    ),
    "assign_then_lookup": (
        "def resolve(name):\n    key = name.casefold()\n    return T[key]\n",
        "name.casefold()",
    ),
    "comprehension": (
        "def resolve(names):\n    return [T[n.lower()] for n in names]\n",
        "n.lower()",
    ),
    "unbound_str_method": (
        "def resolve(name):\n    return T[str.lower(name)]\n",
        "str.lower(name)",
    ),
    "module_bound_alias": (
        "_fold = str.lower\n\ndef resolve(name):\n    return T[_fold(name)]\n",
        "_fold(name)",
    ),
    "local_bound_alias": (
        "def resolve(name):\n    f = str.upper\n    return T[f(name)]\n",
        "f(name)",
    ),
    "separator_rewrite": (
        "def resolve(name):\n    return T[name.replace('-', '_')]\n",
        "name.replace('-', '_')",
    ),
}


@pytest.mark.parametrize("shape", sorted(FOLD_SHAPES))
def test_name_fold_in_a_resolver_turns_the_gate_red(tmp_path: Path, shape: str) -> None:
    source, call = FOLD_SHAPES[shape]
    _write(tmp_path, "reg.py", source)
    entries = static.scan_name_folds(tmp_path, [("reg.py", "resolve")])
    assert f"fold reg.py::resolve: {call}" in entries
    assert _new_against_baseline(entries) == entries


def test_fold_inside_a_method_is_attributed_to_its_qualname(tmp_path: Path) -> None:
    _write(
        tmp_path, "reg.py", "class R:\n    def get(self, name):\n        return T[name.lower()]\n"
    )
    assert static.scan_name_folds(tmp_path, [("reg.py", "R.get")]) == {
        "fold reg.py::R.get: name.lower()"
    }


def test_fold_added_to_a_real_clean_resolver_turns_the_gate_red(tmp_path: Path) -> None:
    """``get_model_class`` does not fold today; one added ``.lower()`` is a new entry."""
    rel = "models/registry.py"
    copy = tmp_path / rel
    copy.parent.mkdir(parents=True)
    shutil.copy(SRC / rel, copy)
    resolver = [(rel, "get_model_class")]
    assert static.scan_name_folds(tmp_path, resolver) == set()
    text = copy.read_text(encoding="utf-8")
    head = "def get_model_class(name: str) -> type[Any]:\n"
    assert head in text
    copy.write_text(text.replace(head, head + "    name = name.lower()\n", 1), encoding="utf-8")
    entries = static.scan_name_folds(tmp_path, resolver)
    assert entries == {"fold models/registry.py::get_model_class: name.lower()"}
    assert _new_against_baseline(entries) == entries


def test_clean_resolver_literal_fold_and_stated_exemption_stay_green(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "reg.py",
        """\
        def clean(name):
            return T[name]

        def literal(name):
            return T["UNET".lower()] if name else None

        def inspects(name):
            ann_str = str(T[name])
            return "list" in ann_str.lower()
        """,
    )
    resolvers = [("reg.py", "clean"), ("reg.py", "literal"), ("reg.py", "inspects")]
    static.FOLD_EXEMPT[("reg.py", "inspects")] = frozenset({"ann_str"})
    try:
        assert static.scan_name_folds(tmp_path, resolvers) == set()
    finally:
        del static.FOLD_EXEMPT[("reg.py", "inspects")]
    assert static.scan_name_folds(tmp_path, resolvers) == {"fold reg.py::inspects: ann_str.lower()"}


def test_a_listed_resolver_that_moved_fails_loudly(tmp_path: Path) -> None:
    _write(tmp_path, "reg.py", "def renamed(name):\n    return name\n")
    with pytest.raises(LookupError, match="resolve"):
        static.scan_name_folds(tmp_path, [("reg.py", "resolve")])


def test_unparseable_file_is_reported_not_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "src/spectramr/broken.py", "ALIASES = {\n")
    with pytest.raises(RuntimeError, match="cannot parse"):
        static.scan_alias_tables(tmp_path / "src", tmp_path)


# --------------------------------------------------------------------------- shrink-only update
SEEDED = "alias loss_registry[seeded_l1] -> l1"


def _seeded_baseline(tmp_path: Path) -> Path:
    """A copy of the committed baseline carrying one seeded alias, so the plants do not
    depend on the committed file still listing any loss alias."""
    baseline = tmp_path / "baseline.txt"
    shutil.copy(BASELINE, baseline)
    with baseline.open("a", encoding="utf-8") as fh:
        fh.write(f"{SEEDED}\n")
    return baseline


def test_removing_an_alias_stays_green_and_the_update_shrinks_the_baseline(tmp_path: Path) -> None:
    baseline = _seeded_baseline(tmp_path)
    before = ratchet.load(baseline)
    removed = SEEDED
    assert ratchet.check(baseline, before - {removed}, "h", update=False) == set()
    assert ratchet.check(baseline, before - {removed}, "h", update=True) == set()
    assert ratchet.load(baseline) == before - {removed}


def test_update_mode_cannot_admit_a_new_alias(tmp_path: Path) -> None:
    baseline = _seeded_baseline(tmp_path)
    before = ratchet.load(baseline)
    planted = "alias loss_registry[planted_l1] -> l1"
    assert ratchet.check(baseline, before | {planted}, "h", update=True) == {planted}
    assert ratchet.load(baseline) == before
    removed = SEEDED
    # A removal and an addition together: the file shrinks, the addition stays red.
    current = (before - {removed}) | {planted}
    assert ratchet.check(baseline, current, "h", update=True) == {planted}
    assert ratchet.load(baseline) == before - {removed}


def test_the_gate_composes_every_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping one scanner from ``current_entries`` would leave every plant above green."""
    from tests.architecture import test_one_name_per_class as gate

    monkeypatch.setattr(gate._name_surfaces_static, "scan_alias_tables", lambda *a: {"alias A"})
    monkeypatch.setattr(gate._name_surfaces_static, "scan_name_folds", lambda *a: {"fold F"})
    monkeypatch.setattr(gate._name_surfaces_live, "live_inputs", lambda: {})
    monkeypatch.setattr(gate._name_surfaces_live, "live_entries", lambda inputs: {"m2o L"})
    assert gate.current_entries() == {"alias A", "fold F", "m2o L"}


def test_a_hidden_model_name_may_be_relabelled_but_no_other_alias_may_appear(
    tmp_path: Path,
) -> None:
    """A ``differs`` name that becomes an honest alias is the same debt; a fresh alias is not."""
    baseline = tmp_path / "baseline.txt"
    hidden = "differs model_factory[vqx]: pkg.Built != pkg.Described"
    baseline.write_text(f"{hidden}\nalias loss_registry[mae] -> l1\n", encoding="utf-8")
    relabel = {
        "alias model_registry[vqx] -> vqx_generator",
        "m2o model_registry: pkg.Built <- vqx",
        "m2o model_registry: pkg.Built <- vqx_generator",
    }
    fresh = "alias model_registry[brand_new] -> vqx_generator"
    current = {"alias loss_registry[mae] -> l1"} | relabel | {fresh}
    assert ratchet.check(baseline, current, "h", update=True) == {fresh}
    assert ratchet.load(baseline) == {"alias loss_registry[mae] -> l1"} | relabel

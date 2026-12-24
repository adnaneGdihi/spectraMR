"""Production builds its loaders through the plane entry only: ``DataPipelineDirector.build_dataloaders``.

The torchio loader entry (``build_legacy_dataloaders``) and its builders are deleted; a reference
to any of those names, in ``src/`` or ``scripts/``, is a way for a run to build a loader the plane
did not. Any reference counts (an attribute, a name, an import, or the string ``getattr`` takes),
not only a call; a definition is not a reference. ``TWIN_OWNERS`` lists the files that may name
them and only shrinks: it is empty.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ENTRY_TWIN = "build_legacy_dataloaders"
BUILDER_TWINS = frozenset(
    {"DataLoaderBuilder", "TorchIOQueueBuilder", "build_train_loader", "build_val_loader"}
)
TWIN_OWNERS: tuple[str, ...] = ()
SCANNED = ("src", "scripts")
REPO = Path(__file__).resolve().parents[2]


def _named(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.alias):
        return node.name
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _references(tree: ast.AST, names: frozenset[str]) -> list[int]:
    return [n.lineno for n in ast.walk(tree) if _named(n) in names]


def violations(root: Path, owners: tuple[str, ...] = TWIN_OWNERS) -> list[str]:
    """Every reference to a legacy loader entry or builder under ``src/`` and ``scripts/``
    outside the files allowed to name it."""
    found = []
    for base in SCANNED:
        for path in sorted((root / base).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8")
            if not any(n in text for n in (ENTRY_TWIN, *BUILDER_TWINS)):
                continue
            tree = ast.parse(text)
            lines = _references(tree, frozenset({ENTRY_TWIN}))
            if rel not in owners:
                lines += _references(tree, BUILDER_TWINS)
            found += [f"{rel}:{line}" for line in sorted(set(lines))]
    return found


def test_production_reaches_loaders_only_through_the_plane_entry():
    assert violations(REPO) == []


def test_the_director_entry_is_the_plane_build():
    import inspect

    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector as Director,
    )

    assert "preflight_plane" in inspect.getsource(Director.build_dataloaders)
    assert "validated_plane_spec" in inspect.getsource(Director.preflight_plane)
    assert not hasattr(Director, ENTRY_TWIN)


def _tree(tmp_path: Path, rel: str, source: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("src/spectramr/pipelines/run.py", "loaders = director.build_legacy_dataloaders()\n"),
        ("src/spectramr/infrastructure/x.py", "build = d.build_legacy_dataloaders\nbuild()\n"),
        ("src/spectramr/cli/x.py", "getattr(d, 'build_legacy_dataloaders')()\n"),
        ("scripts/train_now.py", "from x import build_legacy_dataloaders\n"),
        ("scripts/cluster/other/run.py", "d.build_legacy_dataloaders()\n"),
        ("scripts/cluster/native_validation/run.py", "d.build_legacy_dataloaders()\n"),
        ("src/spectramr/pipelines/x.py", "from y import DataLoaderBuilder as B\n"),
        ("src/spectramr/cli/y.py", "loader = DataLoaderBuilder(cfg, dataset=ds).build()\n"),
        ("src/spectramr/cli/z.py", "q = TorchIOQueueBuilder.build_train_queue(ds, cfg)\n"),
        ("src/spectramr/data/x.py", "loader = source.build_train_loader(route, request)\n"),
        ("scripts/val.py", "loader = build_val_loader(d, b, ds, 1, False)\n"),
    ],
)
def test_a_planted_legacy_reference_turns_the_check_red(tmp_path, rel, source):
    assert violations(_tree(tmp_path, rel, source)) == [f"{rel}:1"]


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("tests/unit/test_x.py", "d.build_legacy_dataloaders()\n"),
        ("src/spectramr/x.py", "d.build_dataloaders()\n"),
        (
            "src/spectramr/director.py",
            "class D:\n    def build_legacy_dataloaders(self):\n        pass\n",
        ),
        ("src/spectramr/doc.py", '"""Mentions build_legacy_dataloaders and DataLoaderBuilder."""\n'),
        ("src/spectramr/own.py", "loader = DataLoaderBuilder(cfg, dataset=ds).build()\n"),
    ],
)
def test_the_plane_entry_a_definition_or_a_listed_owner_stays_green(tmp_path, rel, source):
    assert violations(_tree(tmp_path, rel, source), ("src/spectramr/own.py",)) == []

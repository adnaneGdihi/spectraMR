"""The rename fixer's per-file key index answers exactly what the old line scanner answers.

``migrate_file`` used to call the line scanner (now ``_find_path_oracle.find_path``) once
per RENAMES record per file; it now asks ``_key_index``. The fixer rewrites experiment YAMLs, so the index
is held to the scanner on the quirks of indent-based descent (duplicate blocks, lists at
the key's indent, block scalars, a dedent that ends a level) and on a corpus sample, and
``migrate_file`` must write the same bytes either way.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests.unit.scripts._find_path_oracle import find_path
from tests.utils.corpus import tracked_yamls
from tests.utils.repo_scripts import require_repo_file

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MOD_PATH = _REPO_ROOT / "scripts" / "ci" / "migrate_config_keys.py"


def _load_migrator(name: str):
    spec = importlib.util.spec_from_file_location(name, _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mck = _load_migrator("_mck_index")


def _queried_paths(index_keys) -> set[tuple[str, ...]]:
    """Every path the fixer can ask for, every path the index holds, and near misses."""
    paths: set[tuple[str, ...]] = set(index_keys)
    for rec in mck.RENAMES.values():
        for dotted in (rec.legacy, rec.canonical):
            parts = tuple(dotted.split("."))
            paths.update(parts[:n] for n in range(1, len(parts) + 1))
    for key in list(paths):
        paths.add((*key, "absent_child"))
        paths.add(("absent_parent", *key))
    return paths


def _assert_index_matches_scan(text: str) -> int:
    lines = text.splitlines(keepends=True)
    index = mck._key_index(lines)
    paths = _queried_paths(index)
    for path in paths:
        assert index.get(path) == find_path(mck, lines, list(path)), path
    return len(paths)


QUIRKS = {
    "duplicate_block_first_wins": "data:\n  a: 1\nmodel:\n  b: 2\ndata:\n  only_second: 3\n",
    "duplicate_leaf_first_wins": "data:\n  a: 1\n  a: 2\n",
    "list_at_key_indent": "transforms:\n- name: flip\n  p: 0.5\n- name: crop\nafter: 1\n",
    "list_indented": "loss:\n  losses:\n    - name: l1\n      weight: 1\n  weight: 2\n",
    "block_scalar_with_colons": "notes: |\n  foo: bar\n  baz: qux\nreal:\n  key: 1\n",
    "dedent_ends_level": "a:\n    b: 1\n  c: 2\nd: 3\n",
    "inline_mapping_is_opaque": "optimization: {lr: 1, beta: 2}\ntraining:\n  epochs: 3\n",
    "quoted_keys": "\"data\":\n  'batch_size': 4\ndata2:\n  x: 1\n",
    "comments_and_blanks": "# head: 1\n\ndata:\n  # a: commented\n\n  a: 1  # tail: x\n",
    "line_without_colon_at_level": "data:\n  a\n  a: 1\n",
    "colon_in_value": "url: http://x:8080\nm:\n  k: 'a: b'\n",
    "first_line_indented": "  a: 1\nb: 2\n",
    "empty": "",
}


@pytest.mark.parametrize("name", sorted(QUIRKS))
def test_index_matches_the_scanner_on_descent_quirks(name):
    _assert_index_matches_scan(QUIRKS[name])


def _corpus_sample() -> list[Path]:
    files = tracked_yamls(require_repo_file("experiments"))
    return files[::40]


def test_index_matches_the_scanner_on_a_corpus_sample():
    files = _corpus_sample()
    assert len(files) > 30, "the corpus sample is too small to mean anything"
    compared = sum(_assert_index_matches_scan(p.read_text(errors="ignore")) for p in files)
    assert compared > len(files) * len(mck.RENAMES)


def test_memo_follows_mutation():
    lines = mck._Lines(["data:\n", "  a: 1\n"])
    assert mck._find(lines, ["data", "a"]) == (1, 2)
    lines.insert(0, "model:\n")
    assert mck._find(lines, ["data", "a"]) == (2, 2)
    lines[2] = "  b: 1\n"
    assert mck._find(lines, ["data", "a"]) is None
    del lines[0:2]
    lines[0:0] = ["data:\n"]
    assert mck._find(lines, ["data", "b"]) == (1, 2)


def test_the_index_is_built_once_per_document_state(monkeypatch):
    built = []
    real = mck._key_index
    monkeypatch.setattr(mck, "_key_index", lambda lines: built.append(1) or real(lines))
    lines = mck._Lines(["data:\n", "  a: 1\n"])
    for _ in range(3):
        assert mck._find(lines, ["data", "a"]) == (1, 2)
    assert len(built) == 1
    lines.insert(0, "model:\n")
    assert mck._find(lines, ["data", "a"]) == (2, 2)
    assert len(built) == 2


def _plant_retired_keys(text: str, posture: str, limit: int) -> tuple[str, int]:
    """Write up to ``limit`` retired spellings of ``posture`` records back into a real arm.

    The corpus is drained, so a real arm gives the fixer nothing to move. Each planted key
    sits under its legacy parent block (or at top level), copying the canonical value when
    the arm declares it so the redundant-drop branch runs as well as the moves.
    """
    planted = 0
    text = text if text.endswith("\n") else text + "\n"
    for rec in mck.RENAMES.values():
        if rec.posture != posture or planted >= limit:
            continue
        lines = text.splitlines(keepends=True)
        index = mck._key_index(lines)
        *parent, leaf = rec.legacy.split(".")
        if (*parent, leaf) in index:
            continue
        value = "true" if rec.value_transform == "negate" else "7"
        dst = index.get(tuple(rec.canonical.split(".")))
        if dst is not None and rec.value_transform != "negate":
            rest = lines[dst[0]].split(":", 1)[1].split("#", 1)[0].strip()
            value = rest or value
        if parent:
            hit = index.get(tuple(parent))
            if hit is None or not lines[hit[0]].split("#", 1)[0].rstrip().endswith(":"):
                continue
            nxt = next(
                (j for j in range(hit[0] + 1, len(lines)) if mck._is_content(lines[j])), None
            )
            if nxt is None or mck._indent_of(lines[nxt]) <= hit[1]:
                continue
            if lines[nxt].lstrip().startswith("- "):
                continue
            row = f"{' ' * mck._indent_of(lines[nxt])}{leaf}: {value}\n"
            candidate = "".join([*lines[: hit[0] + 1], row, *lines[hit[0] + 1 :]])
        else:
            candidate = text + f"{leaf}: {value}\n"
        try:
            mck._load(candidate)
        except Exception:
            continue
        text, planted = candidate, planted + 1
    return text, planted


def _loadable_arms(count: int) -> list[Path]:
    arms = [
        p
        for p in tracked_yamls(require_repo_file("experiments"))
        if mck._is_loadable(p.read_text(errors="ignore"))
    ]
    return arms[:: max(1, len(arms) // count)][:count]


@pytest.mark.parametrize("posture", sorted({r.posture for r in mck.RENAMES.values()}))
def test_migrate_file_writes_the_same_bytes_as_the_scanner(posture, tmp_path, monkeypatch):
    records = {k: r for k, r in mck.RENAMES.items() if r.posture == posture}
    scan = _load_migrator(f"_mck_scan_reference_{posture}")
    monkeypatch.setattr(scan, "_find", lambda lines, path: find_path(scan, lines, path))
    migrated = 0
    for arm in _loadable_arms(8):
        text, planted = _plant_retired_keys(arm.read_text(), posture, limit=12)
        if not planted:
            continue
        a = tmp_path / "indexed" / arm.name
        b = tmp_path / "scanned" / arm.name
        for dst in (a, b):
            dst.parent.mkdir(exist_ok=True)
            dst.write_text(text)
        out_a = mck.migrate_file(a, apply=True, records=records)
        out_b = scan.migrate_file(b, apply=True, records=records)
        assert [s.replace(str(a), "") for s in out_a] == [s.replace(str(b), "") for s in out_b]
        assert a.read_bytes() == b.read_bytes(), arm
        migrated += sum("MIGRATED" in line for line in out_a)
    assert migrated >= 5, f"only {migrated} {posture} migrations exercised; the plant went vacuous"

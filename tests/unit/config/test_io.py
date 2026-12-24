"""Tests for ``spectramr.config.io`` — raw YAML I/O for build-time tools.

This helper is the SSOT-compliant escape valve: legitimate build-time
code paths (ablation generation, HPO winner-config materialisation)
that need a mutable raw dict route through here instead of calling
``yaml.safe_load`` directly. The pre-commit guard
``tests/unit/test_no_yaml_reparse.py`` still passes because
``src/config/`` is the allowed subtree.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import pytest
import yaml

from spectramr.config import io
from spectramr.config.io import DuplicateKeyError, read_yaml_dict, write_yaml_dict


def test_read_yaml_dict_returns_dict(tmp_path: Path) -> None:
    """A simple YAML file round-trips through ``read_yaml_dict`` as a dict."""
    p = tmp_path / "config.yaml"
    p.write_text("a: 1\nb:\n  c: 2\n")
    out = read_yaml_dict(p)
    assert out == {"a": 1, "b": {"c": 2}}


def test_read_yaml_dict_empty_file_returns_empty_dict(tmp_path: Path) -> None:
    """An empty YAML file yields an empty dict, never ``None``."""
    p = tmp_path / "empty.yaml"
    p.write_text("")
    assert read_yaml_dict(p) == {}


def test_read_yaml_dict_raises_on_missing_file(tmp_path: Path) -> None:
    """Missing file raises ``FileNotFoundError`` (not a silent empty result)."""
    with pytest.raises(FileNotFoundError, match="YAML file not found"):
        read_yaml_dict(tmp_path / "does_not_exist.yaml")


def test_write_yaml_dict_creates_parent_dirs(tmp_path: Path) -> None:
    """Nested output directories are created on demand."""
    target = tmp_path / "deep" / "nested" / "config.yaml"
    write_yaml_dict({"x": 1}, target)
    assert target.exists()


def test_round_trip_preserves_structure(tmp_path: Path) -> None:
    """``read_yaml_dict ∘ write_yaml_dict`` preserves dict structure."""
    data = {"model": {"type": "unet", "depth": 4}, "lr": 1e-4, "seeds": [0, 1, 42]}
    target = tmp_path / "config.yaml"
    write_yaml_dict(data, target)
    assert read_yaml_dict(target) == data


# PyYAML keeps the last of two equal keys without a word; a generated arm once
# carried two ``model:`` blocks and trained the control model under the B2 name (#2963).


@pytest.mark.parametrize(
    ("text", "key", "line"),
    [
        ("model:\n  a: 1\ndata:\n  b: 2\nmodel:\n  a: 3\n", "model", 5),
        ("model:\n  depth: 4\n  width: 8\n  depth: 6\n", "depth", 4),
        ("losses:\n  - name: l1\n    weight: 1\n    name: l2\n", "name", 4),
        ("model: {depth: 4, depth: 6}\n", "depth", 1),
    ],
    ids=["top_level", "nested", "inside_list_item", "flow_style_same_line"],
)
def test_read_yaml_dict_rejects_a_repeated_key(
    tmp_path: Path, text: str, key: str, line: int
) -> None:
    p = tmp_path / "dup.yaml"
    p.write_text(text)
    with pytest.raises(DuplicateKeyError, match=rf"'{key}'.*line {line}"):
        read_yaml_dict(p)


def test_a_key_overriding_a_merged_anchor_is_not_a_duplicate(tmp_path: Path) -> None:
    p = tmp_path / "merge.yaml"
    p.write_text("base: &b\n  lr: 1\n  wd: 0\narm:\n  <<: *b\n  lr: 2\n")
    assert read_yaml_dict(p)["arm"] == {"lr": 2, "wd": 0}


def test_training_settings_rejects_a_repeated_key(tmp_path: Path) -> None:
    from spectramr.config.settings import TrainingSettings

    p = tmp_path / "arm.yaml"
    p.write_text("config_version: '1.0'\nmodel:\n  model_type: a\nmodel:\n  model_type: b\n")
    with pytest.raises(DuplicateKeyError, match="'model'"):
        TrainingSettings.from_yaml(p)


def test_an_anchor_that_itself_merges_and_overrides_is_not_a_duplicate(tmp_path: Path) -> None:
    # Merging rewrites an aliased node in place, so a check run after it saw the anchor's
    # own override next to the key it had merged in.
    p = tmp_path / "nested_merge.yaml"
    p.write_text(
        "a:\n  base: &base\n    lr: 1\n  opt: &opt\n    <<: *base\n    lr: 2\nb:\n  <<: *opt\n"
    )
    assert read_yaml_dict(p)["b"] == {"lr": 2}


def test_an_unhashable_key_stays_a_yaml_error(tmp_path: Path) -> None:
    p = tmp_path / "unhashable.yaml"
    p.write_text("? [a, b]\n: 1\n")
    with pytest.raises(yaml.YAMLError, match="unhashable"):
        read_yaml_dict(p)


# Characterisation of the strict loader's contract, run on the libyaml base and on the
# pure-Python base it falls back to, so both installs accept and reject the same files.

_PY_STRICT = type("_PyStrict", (io.RejectDuplicateKeys, yaml.SafeLoader), {})
_BASES = [pytest.param(_PY_STRICT, id="pure_python")]
if io.HAVE_LIBYAML:
    _BASES.append(pytest.param(io.StrictSafeLoader, id="libyaml"))

_REJECTED = {
    "int_vs_float": ("1: a\n1.0: b\n", "found duplicate key 1.0 on line 2 (first on line 1)"),
    "yes_vs_true": ("yes: a\ntrue: b\n", "found duplicate key True on line 2 (first on line 1)"),
    "on_vs_True": ("on: a\nTrue: b\n", "found duplicate key True on line 2 (first on line 1)"),
    "true_vs_1": ("true: a\n1: b\n", "found duplicate key 1 on line 2 (first on line 1)"),
    "null_vs_tilde": ("null: a\n~: b\n", "found duplicate key None on line 2 (first on line 1)"),
    "hex_vs_int": ("0x10: a\n16: b\n", "found duplicate key 16 on line 2 (first on line 1)"),
    "date_vs_date": (
        "2026-01-01: a\n2026-01-01: b\n",
        "found duplicate key datetime.date(2026, 1, 1) on line 2 (first on line 1)",
    ),
    "dup_inside_merged_anchor": (
        "a: &a\n  x: 1\n  x: 2\nc:\n  <<: *a\n",
        "found duplicate key 'x' on line 3 (first on line 2)",
    ),
    "override_then_dup": (
        "a: &a {lr: 1}\nc:\n  <<: *a\n  lr: 2\n  lr: 3\n",
        "found duplicate key 'lr' on line 5 (first on line 4)",
    ),
    "dup_in_inline_merge_value": (
        "c:\n  <<: {x: 1, x: 2}\n",
        "found duplicate key 'x' on line 2 (first on line 2)",
    ),
    "alias_as_key": (
        "k: &k name\n*k : 1\nname: 2\n",
        "found duplicate key 'name' on line 3 (first on line 1)",
    ),
    "deep_nested": ("a:\n  b:\n    c:\n      d: 1\n      d: 2\n", "found duplicate key 'd' on line 5"),
    "seq_of_flow_maps": ("- {a: 1}\n- {a: 1, a: 2}\n", "found duplicate key 'a' on line 2"),
}

_ACCEPTED = {
    "int_vs_str": ("1: a\n'1': b\n", {1: "a", "1": "b"}),
    "date_vs_str": (
        "2026-01-01: a\n'2026-01-01': b\n",
        {datetime.date(2026, 1, 1): "a", "2026-01-01": "b"},
    ),
    "two_merge_keys_last_wins": (
        "a: &a {x: 1, y: 1}\nb: &b {x: 2, z: 2}\nc:\n  <<: *a\n  <<: *b\n",
        {"a": {"x": 1, "y": 1}, "b": {"x": 2, "z": 2}, "c": {"x": 2, "y": 1, "z": 2}},
    ),
    "merge_list_first_wins": (
        "a: &a {x: 1}\nb: &b {x: 2}\nc:\n  <<: [*a, *b]\n",
        {"a": {"x": 1}, "b": {"x": 2}, "c": {"x": 1}},
    ),
    "key_before_merge_still_overrides": (
        "a: &a {lr: 1, wd: 0}\nc:\n  lr: 2\n  <<: *a\n",
        {"a": {"lr": 1, "wd": 0}, "c": {"lr": 2, "wd": 0}},
    ),
    "alias_reused_twice": ("a: &a {x: 1}\nb: *a\nc: *a\n", {"a": {"x": 1}, "b": {"x": 1}, "c": {"x": 1}}),
    "timestamps": (
        "t: 2026-01-01 10:00:00\nd: 2026-01-01\n",
        {"t": datetime.datetime(2026, 1, 1, 10, 0), "d": datetime.date(2026, 1, 1)},
    ),
    "empty": ("", None),
    "comment_only": ("# nothing\n", None),
    "list_document": ("- 1\n- 2\n", [1, 2]),
    "scalar_document": ("5\n", 5),
}


@pytest.mark.parametrize("loader", _BASES)
@pytest.mark.parametrize(("text", "problem"), _REJECTED.values(), ids=list(_REJECTED))
def test_strict_loader_rejects(loader: type, text: str, problem: str) -> None:
    with pytest.raises(DuplicateKeyError) as info:
        yaml.load(text, Loader=loader)
    assert info.value.problem.startswith(problem)
    assert info.value.context == "while constructing a mapping"


@pytest.mark.parametrize("loader", _BASES)
@pytest.mark.parametrize(("text", "expected"), _ACCEPTED.values(), ids=list(_ACCEPTED))
def test_strict_loader_accepts(loader: type, text: str, expected: object) -> None:
    loaded = yaml.load(text, Loader=loader)
    assert loaded == expected
    assert repr(loaded) == repr(expected)  # key types and order, not just equality


@pytest.mark.parametrize(("text", "expected"), [("", {}), ("[]\n", {}), ("- 1\n", [1]), ("5\n", 5)])
def test_read_yaml_dict_passes_a_non_mapping_document_through(
    tmp_path: Path, text: str, expected: object
) -> None:
    p = tmp_path / "doc.yaml"
    p.write_text(text)
    assert read_yaml_dict(p) == expected


def test_training_settings_rejects_a_non_mapping_document(tmp_path: Path) -> None:
    from spectramr.config.settings import TrainingSettings

    p = tmp_path / "empty.yaml"
    p.write_text("")
    with pytest.raises(ValueError, match="must be a dictionary at root level, got NoneType"):
        TrainingSettings.from_yaml(p)


@pytest.mark.skipif(not io.HAVE_LIBYAML, reason="PyYAML built without libyaml")
def test_strict_loader_uses_libyaml_when_present() -> None:
    assert issubclass(io.StrictSafeLoader, yaml.CSafeLoader)


def test_without_libyaml_the_pure_python_base_is_chosen_loudly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    with caplog.at_level(logging.WARNING, logger=io.__name__):
        base, have = io._select_safe_loader_base()
    assert (base, have) == (yaml.SafeLoader, False)
    assert "no libyaml binding" in caplog.text

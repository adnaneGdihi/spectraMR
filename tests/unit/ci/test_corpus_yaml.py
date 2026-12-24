"""``scripts/ci/corpus_yaml.py`` parses exactly as ``yaml.safe_load`` does, with or without libyaml."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from tests.utils.corpus import tracked_yamls
from tests.utils.repo_scripts import require_repo_file

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HELPER = require_repo_file("scripts/ci/corpus_yaml.py")


def _load_helper(name: str = "_corpus_yaml_under_test"):
    spec = importlib.util.spec_from_file_location(name, _HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def helper():
    return _load_helper()


def _outcome(fn, text: str):
    try:
        return ("ok", repr(fn(text)))
    except yaml.YAMLError as exc:
        return ("err", type(exc).__name__)


# Each case is a place where a different loader could plausibly disagree with safe_load.
CASES = {
    "empty": "",
    "comment_only": "# nothing here\n",
    "duplicate_key_last_wins": "a: 1\na: 2\n",
    "yaml11_bool": "x: yes\ny: off\n",
    "date": "d: 2024-01-01\n",
    "exponent_without_dot_is_str": "lr: 1e-4\n",
    "nan_and_inf": "n: .nan\ni: -.inf\n",
    "anchor_alias_merge": "base: &b {k: 1}\nderived:\n  <<: *b\n  j: 2\n",
    "flow_and_block": "a: [1, {b: c}]\nd:\n- 1\n- x\n",
    "octal_and_sexagesimal": "o: 0o17\nl: 017\ns: 1:30\n",
    "python_tag_refused": "!!python/object/apply:os.system ['true']\n",
    "multi_document_refused": "a: 1\n---\nb: 2\n",
    "syntax_error": "a: [1, 2\n",
    "tab_indent": "a:\n\tb: 1\n",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_safe_load(helper, name):
    text = CASES[name]
    assert _outcome(helper.safe_load, text) == _outcome(yaml.safe_load, text)


def test_absent_libyaml_says_so_and_parses_the_same(monkeypatch, capsys):
    monkeypatch.delattr(yaml, "CSafeLoader")
    fallback = _load_helper("_corpus_yaml_without_libyaml")
    assert fallback.HAVE_LIBYAML is False
    assert fallback.LOADER_NAME == "SafeLoader"
    assert "no libyaml binding" in capsys.readouterr().err
    for text in CASES.values():
        assert _outcome(fallback.safe_load, text) == _outcome(yaml.safe_load, text)


def test_present_libyaml_is_used_silently(capsys):
    if not yaml.__with_libyaml__:
        pytest.skip("this PyYAML has no libyaml binding")
    module = _load_helper("_corpus_yaml_with_libyaml")
    assert module.HAVE_LIBYAML is True
    assert module.LOADER_NAME == "CSafeLoader"
    assert capsys.readouterr().err == ""


def test_iter_documents_yields_caught_errors_and_raises_the_rest(helper, tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("a: 1\n")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1, 2\n")
    got = list(helper.iter_documents([good, bad], catch=(yaml.YAMLError,)))
    assert got[0] == (good, {"a": 1}, None)
    assert got[1][0] == bad and got[1][1] is None
    assert isinstance(got[1][2], yaml.YAMLError)
    with pytest.raises(yaml.YAMLError):
        list(helper.iter_documents([bad]))


def test_iter_documents_passes_decoding_through(helper, tmp_path):
    latin = tmp_path / "latin.yaml"
    latin.write_bytes(b"name: ros\xe9\n")
    with pytest.raises(UnicodeDecodeError):
        list(helper.iter_documents([latin], encoding="utf-8"))
    [(_, doc, err)] = helper.iter_documents([latin], encoding="utf-8", errors="replace")
    assert err is None and doc == {"name": "ros\ufffd"}


def test_sampled_corpus_parses_identically(helper):
    files = tracked_yamls(_REPO_ROOT / "experiments")[::25]
    assert len(files) > 40, "the corpus sample is too small to mean anything"
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        assert _outcome(helper.safe_load, text) == _outcome(yaml.safe_load, text), path

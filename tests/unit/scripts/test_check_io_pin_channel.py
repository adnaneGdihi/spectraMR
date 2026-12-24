"""Planted violations for the channel pin gate: one per shape the rule can take."""

from __future__ import annotations

import importlib.util
import pathlib

SPEC = importlib.util.spec_from_file_location(
    "check_io_pin_channel",
    pathlib.Path(__file__).resolve().parents[3] / "scripts" / "ci" / "check_io_pin_channel.py",
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

REL = "a" * 40  # on main and tagged
DEVC = "b" * 40  # on dev only
SIDE = "c" * 40  # on neither


def _anc(branch: str, rev: str) -> bool:
    return {"main": {REL}, "dev": {REL, DEVC}}[branch].__contains__(rev)


def _tags(rev: str) -> list[str]:
    return ["v0.1.0"] if rev == REL else []


def check(pin: dict, channel: str) -> list[str]:
    return gate.violations(pin, channel, _anc, _tags)


def git(rev: str) -> dict:
    return {"kind": "git", "rev": rev}


def test_release_pin_is_valid_on_both_channels():
    assert check(git(REL), "main") == []
    assert check(git(REL), "dev") == []


def test_dev_commit_is_valid_on_dev_only():
    assert check(git(DEVC), "dev") == []
    assert any("no v* release tag" in v for v in check(git(DEVC), "main"))
    assert any("not reachable" in v for v in check(git(DEVC), "main"))


def test_side_branch_commit_is_refused_everywhere():
    assert any("side branch" in v for v in check(git(SIDE), "dev"))
    assert check(git(SIDE), "main")


def test_branch_name_instead_of_commit_is_refused():
    assert any("not a commit" in v for v in check(git("merge/second"), "dev"))


def test_prerelease_index_spec_refused_on_main_only():
    spec = {"kind": "index", "spec": "spectramr-io>=0.2.0.dev3"}
    assert check(spec, "dev") == []
    assert any("pre-release" in v for v in check(spec, "main"))
    assert check({"kind": "index", "spec": "spectramr-io>=0.1.0,<0.2"}, "main") == []


def test_missing_declaration_is_refused():
    assert check({"kind": "missing"}, "dev")


def test_read_pin_shapes():
    git_src = {"tool": {"uv": {"sources": {"spectramr-io": {"git": "u", "rev": REL}}}}}
    assert gate.read_pin(git_src) == git(REL)
    idx = {"project": {"dependencies": ["numpy", "spectramr_io>=0.1,<0.2"]}}
    assert gate.read_pin(idx)["kind"] == "index"
    assert gate.read_pin({})["kind"] == "missing"

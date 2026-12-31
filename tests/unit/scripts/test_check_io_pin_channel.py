"""Planted violations for the channel pin gate: one per shape the rule can take."""

from __future__ import annotations

import importlib.util
import pathlib
import tomllib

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


def lock(asked: str = DEVC, resolved: str = DEVC, required: str = DEVC) -> dict:
    url = "https://github.com/adnaneGdihi/spectramr_io?rev="
    needs = [{"name": "spectramr-io", "git": url + required}]
    return {
        "package": [
            {"name": "spectramr", "metadata": {"requires-dist": needs}},
            {"name": "spectramr-io", "source": {"git": f"{url}{asked}#{resolved}"}},
        ]
    }


def test_a_lock_on_the_pinned_commit_is_valid():
    assert gate.lock_violations(git(DEVC), lock()) == []
    assert gate.lock_violations({"kind": "index", "spec": "spectramr-io>=0.1"}, {}) == []


def test_a_lock_that_names_another_commit_is_refused():
    assert "resolves to `cccc" in gate.lock_violations(git(DEVC), lock(resolved=SIDE))[0]
    assert "resolves to ``" in gate.lock_violations(git(DEVC), lock(resolved=""))[0]
    assert "asks for `cccc" in gate.lock_violations(git(DEVC), lock(asked=SIDE))[0]
    assert "asks for `cccc" in gate.lock_violations(git(DEVC), lock(required=SIDE))[0]
    assert "0 entries" in gate.lock_violations(git(DEVC), {"package": []})[0]


def test_the_tracked_lock_is_on_the_pin():
    root = pathlib.Path(__file__).resolve().parents[3]
    pin, tracked = (tomllib.loads((root / n).read_text()) for n in ("pyproject.toml", "uv.lock"))
    assert gate.lock_violations(gate.read_pin(pin), tracked) == []

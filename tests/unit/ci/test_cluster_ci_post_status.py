"""Planted violations for the commit-status poster: a bad verdict must never read as success."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parents[3] / "scripts" / "ci" / "cluster_ci" / "post_status.py"
)
_SPEC = importlib.util.spec_from_file_location("post_status", _PATH)
post = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(post)


def test_success_and_failure_map_exactly():
    assert post.payload("required: SUCCESS\nlanes ...", "required")["state"] == "success"
    assert post.payload("required: FAILURE\n", "release-required")["state"] == "failure"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "\n",
        "required: INCOMPLETE",
        "required: success",
        "SUCCESS",
        "required:SUCCESS",
        "release-required: SUCCESS",
        "# required: SUCCESS",
        "x\nrequired: SUCCESS",
    ],
)
def test_anything_else_raises_never_success(text):
    with pytest.raises(ValueError):
        post.payload(text, "required")


def test_unknown_context_raises():
    with pytest.raises(ValueError):
        post.payload("required: SUCCESS", "ci/other")


def test_main_refuses_a_bad_verdict_with_exit_2(tmp_path, monkeypatch, capsys):
    v = tmp_path / "v.txt"
    v.write_text("required: PASS\n")
    monkeypatch.setattr(
        "sys.argv",
        [
            "p",
            "--verdict",
            str(v),
            "--repo",
            "o/r",
            "--sha",
            "a" * 40,
            "--context",
            "required",
            "--dry-run",
        ],
    )
    assert post.main() == 2

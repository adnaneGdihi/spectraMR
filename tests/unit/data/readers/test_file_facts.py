"""The per-process fact store answers once per question and file version, and never stale."""

from __future__ import annotations

import os

import pytest

from spectramr.data.readers import file_facts as facts


@pytest.fixture(autouse=True)
def _empty_store():
    facts.forget_facts()
    yield
    facts.forget_facts()


def _counting(answer):
    calls = []

    def resolve():
        calls.append(1)
        return answer

    return resolve, calls


def test_one_resolve_per_question_and_file_version(tmp_path):
    p = tmp_path / "a.h5"
    p.write_bytes(b"x")
    resolve, calls = _counting(("kspace", None))
    for _ in range(3):
        assert facts.file_fact(p, "q", resolve) == ("kspace", None)
    assert len(calls) == 1
    facts.file_fact(p, "other question", resolve)
    assert len(calls) == 2


def test_a_rewritten_file_has_its_facts_resolved_again(tmp_path):
    p = tmp_path / "a.h5"
    p.write_bytes(b"x")
    resolve, calls = _counting(True)
    facts.file_fact(p, "q", resolve)
    p.write_bytes(b"xy")
    os.utime(p, ns=(1, 1))
    facts.file_fact(p, "q", resolve)
    assert len(calls) == 2


def test_a_replaced_file_has_its_facts_resolved_again(tmp_path):
    path = tmp_path / "a.h5"
    resolve, calls = _counting(1)
    for value in (b"1", b"2"):
        tmp = tmp_path / "tmp.h5"
        tmp.write_bytes(value)
        os.replace(tmp, path)
        facts.file_fact(path, "q", resolve)
    assert len(calls) == 2


def test_a_missing_path_or_a_raising_resolve_is_never_remembered(tmp_path):
    resolve, calls = _counting(False)
    for _ in range(2):
        facts.file_fact(tmp_path / "missing.h5", "q", resolve)
    assert len(calls) == 2
    p = tmp_path / "a.h5"
    p.write_bytes(b"x")

    def boom():
        raise OSError("unreadable")

    with pytest.raises(OSError):
        facts.file_fact(p, "q", boom)
    assert not facts._facts


def test_the_fact_store_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(facts, "MAX_FACTS", 2)
    p = tmp_path / "a.h5"
    p.write_bytes(b"x")
    for q in ("a", "b", "c"):
        facts.file_fact(p, q, lambda: 0)
    assert len(facts._facts) == 2


def test_a_forked_child_keeps_the_facts(tmp_path, monkeypatch):
    p = tmp_path / "a.h5"
    p.write_bytes(b"x")
    facts.file_fact(p, "q", lambda: "answer")
    monkeypatch.setattr(os, "getpid", lambda: -1)
    assert facts.file_fact(p, "q", lambda: pytest.fail("re-resolved")) == "answer"

"""The two helpers the split-program tests use to follow code across modules."""

from __future__ import annotations

import ast
import types

import pytest

from tests.fixtures.loop_source import getsource, loop_source
from tests.fixtures.patch_sites import CallCounter, patch_name
from tests.fixtures.pipeline_source import training_files, training_source


def test_training_source_reads_every_file_of_the_family():
    text = training_source()
    assert "def run_training_pipeline(" in text
    assert "def _execute_training_loop(" in text


def test_an_unknown_area_raises_rather_than_returning_nothing():
    assert training_files("no_such_area") == []
    with pytest.raises(FileNotFoundError):
        training_source("no_such_area")


def test_patch_name_patches_every_module_and_counts_the_call(monkeypatch):
    a, b = types.ModuleType("a"), types.ModuleType("b")
    a.f = b.f = lambda: "real"
    fake = CallCounter("fake")
    patch_name(monkeypatch, "f", fake, a, b)
    assert (a.f(), b.f()) == ("fake", "fake")
    fake.assert_called(2)


def test_patch_name_raises_on_a_module_without_the_name(monkeypatch):
    with pytest.raises(AttributeError):
        patch_name(monkeypatch, "f", CallCounter(), types.ModuleType("empty"))


def test_an_unreached_patch_fails_loudly():
    with pytest.raises(AssertionError, match="never looked up"):
        CallCounter().assert_called()


def test_loop_source_puts_every_stage_back_in_the_one_function():
    text = loop_source()
    tree = ast.parse(text)
    assert [n.name for n in tree.body] == ["_execute_training_loop"]
    assert text.count("    for iteration in pbar:\n") == 1
    # the stage calls, the context plumbing and the STOP protocol are all gone
    for residue in ("ctx.", "StepOutcome", "LoopContext"):
        assert residue not in text, residue
    assert "break" in text and "return {" in text


def test_getsource_passes_other_objects_through():
    assert getsource(training_files).startswith("def training_files(")

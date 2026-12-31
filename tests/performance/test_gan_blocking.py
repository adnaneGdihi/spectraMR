"""The GAN step never waits for the GPU: its metrics stay detached device tensors."""

from __future__ import annotations

import ast
import inspect

import pytest

from spectramr.infrastructure.training.strategies import gan

STEP_METHODS = (
    "train_step",
    "_train_discriminator_step",
    "_train_generator_step",
    "get_last_metrics",
)
_SYNCS = frozenset({"item", "cpu", "numpy", "tolist"})


def _host_syncs(source: str) -> list[str]:
    """The host transfers in a method's code; a docstring example does not count."""
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    methods = [n.func.attr for n in calls if isinstance(n.func, ast.Attribute)]
    builtins = [n.func.id for n in calls if isinstance(n.func, ast.Name)]
    return [m for m in methods if m in _SYNCS] + [b for b in builtins if b == "float"]


def _source(name: str) -> str:
    return inspect.cleandoc(inspect.getsource(vars(gan.GANTrainingStrategy)[name]))


@pytest.mark.parametrize("name", STEP_METHODS)
def test_step_method_has_no_host_sync(name: str) -> None:
    assert _host_syncs(_source(name)) == []


@pytest.mark.parametrize("name", ["_train_discriminator_step", "_train_generator_step"])
def test_step_metrics_are_detached(name: str) -> None:
    source = _source(name)
    assert "_last_step_metrics" in source and ".detach()" in source


@pytest.mark.parametrize("call", ["v.item()", "v.cpu()", "v.numpy()", "v.tolist()", "float(v)"])
def test_a_planted_sync_is_found(call: str) -> None:
    source = _source("_train_generator_step")
    planted = source.replace("v.detach()", call, 1)
    assert planted != source
    assert len(_host_syncs(planted)) == 1

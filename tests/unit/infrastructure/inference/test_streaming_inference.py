"""Absence pin: the dormant streaming inference engine was removed."""

import importlib

import pytest


def test_streaming_inference_module_is_gone() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("spectramr.infrastructure.inference.streaming_inference")

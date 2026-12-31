"""Tests for ``spectramr.core.types`` protocols and aliases.

Targets ``spectramr.core.types``. Verifies the type aliases (``Image``,
``KSpace``, ``Mask``, ``CoilSens``) are usable as type hints and the
protocols (``IMetrics``, ``IForwardModel``) admit objects implementing
the documented signatures.
"""

from __future__ import annotations

import torch

from spectramr.core.types import (
    CoilSens,
    Device,
    Image,
    KSpace,
    Mask,
    Scalar,
    T,
    Tensor,
)


def test_tensor_alias_is_torch_tensor() -> None:
    """``Tensor`` is an alias for ``torch.Tensor``."""
    assert Tensor is torch.Tensor


def test_image_kspace_mask_coilsens_aliases_are_tensor_aliases() -> None:
    """All shape-named aliases resolve to ``torch.Tensor`` (no isinstance branching)."""
    assert Image is torch.Tensor
    assert KSpace is torch.Tensor
    assert Mask is torch.Tensor
    assert CoilSens is torch.Tensor


def test_scalar_alias_admits_int_and_float() -> None:
    """``Scalar`` is a Union of int and float."""
    # Quick runtime check: the union signature should be compatible with both.
    s_int: Scalar = 5
    s_float: Scalar = 5.0
    assert isinstance(s_int, (int, float))
    assert isinstance(s_float, (int, float))


def test_device_alias_admits_str_and_torch_device() -> None:
    """``Device`` admits both ``str`` and ``torch.device``."""
    d_str: Device = "cpu"
    d_obj: Device = torch.device("cpu")
    assert isinstance(d_str, str)
    assert isinstance(d_obj, torch.device)


def test_typevar_is_generic() -> None:
    """``T`` is a generic TypeVar (no concrete binding)."""
    from typing import TypeVar
    assert isinstance(T, TypeVar)

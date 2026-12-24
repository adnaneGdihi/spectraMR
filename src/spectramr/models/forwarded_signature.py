"""A wrapper model's ``forward`` that reports the signature of the backbone it calls."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.nn as nn


@functools.cache
def _with_signature_of(
    function: Callable[..., Any], target: Callable[..., Any], unbound: bool
) -> Any:
    """``function`` reporting the signature of ``target``, which names ``self`` if ``unbound``."""

    @functools.wraps(function)
    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return function(self, *args, **kwargs)

    signature = inspect.signature(target)
    if not unbound:
        this = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
        signature = signature.replace(parameters=[this, *signature.parameters.values()])
    forward.__signature__ = signature  # type: ignore[attr-defined]
    return forward


class reports_backbone_signature:  # noqa: N801 -- used as a decorator
    """A ``forward`` whose bound method reports ``self.backbone.forward``'s signature.

    Strategies choose forward keywords by signature. The method is bound at each access:
    one stored on the instance would run the original's weights in a DataParallel replica.
    """

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function

    def __get__(self, instance: nn.Module | None, owner: type | None = None) -> Any:
        if instance is None:
            return self.function
        if torch.compiler.is_compiling():  # dynamo traces the call and reads no signature
            return self.function.__get__(instance, owner)
        target = instance.backbone.forward
        unbound = isinstance(target, MethodType)
        if unbound:
            target = target.__func__
        return MethodType(_with_signature_of(self.function, target, unbound), instance)

"""``Lambda``: the Python callable is kept and called per image."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from spectramr.data.plane.constants import TYPE
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform

__all__ = ["Lambda"]


class Lambda(Transform):
    def __init__(
        self,
        function: Callable[[torch.Tensor], torch.Tensor],
        types_to_apply: Sequence[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.function = function
        self.types_to_apply = types_to_apply
        self.args_names = ["function", "types_to_apply"]

    def apply_transform(self, subject: Subject) -> Subject:
        images = subject.get_images(
            intensity_only=False, include=self.include, exclude=self.exclude
        )
        for image in images:
            if self.types_to_apply is not None and image[TYPE] not in self.types_to_apply:
                continue
            argument = image.data
            result = self.function(argument)
            if not isinstance(result, torch.Tensor):
                raise ValueError(
                    "The returned value from the callable argument must be"
                    f" of type {torch.Tensor}, not {type(result)}"
                )
            if result.ndim != argument.ndim:
                raise ValueError(
                    "The number of dimensions of the returned value must"
                    f" be {argument.ndim}, not {result.ndim}"
                )
            image.set_data(result)
        return subject

"""``Compose`` and ``OneOf``, as torchio's: ordered application and one weighted draw.

Both copy the subject once (copy-on-write) and run their members owned, so a chain of native
operations copies no voxel; a member that is not a plane transform gets materialised data first,
since it may write in place.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from spectramr.data.plane import draws
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import RandomTransform, Transform


def call_owned(transform, subject):
    """Run ``transform`` on a subject the caller already owns."""
    owned = getattr(transform, "_plane_call_owned", None)
    if owned is not None:
        return owned(subject)
    if isinstance(subject, Subject):
        subject._plane_materialize()
    return transform(subject)


def call_fresh(transform, subject):
    """Run ``transform`` on an item its dataset just built (``TransformCore._plane_call_fresh``)."""
    fresh = getattr(transform, "_plane_call_fresh", None)
    return transform(subject) if fresh is None else fresh(subject)


class Compose(Transform):
    _plane_records_history = False
    _plane_compose = True

    def __init__(self, transforms: Sequence[Transform] | Mapping[str, Transform], **kwargs):
        super().__init__(parse_input=False, **kwargs)
        if isinstance(transforms, Mapping):
            for key in transforms:
                if not isinstance(key, str):
                    raise TypeError(
                        "All keys in the transforms dictionary must be strings,"
                        f" but got key {key!r} of type {type(key).__name__!r}"
                    )
            self._names: dict[str, int] = {name: i for i, name in enumerate(transforms)}
            transforms_list = list(transforms.values())
        else:
            self._names = {}
            transforms_list = list(transforms)
        for transform in transforms_list:
            if not callable(transform):
                raise TypeError(
                    "One or more of the objects passed to the Compose"
                    f' transform are not callable: "{transform}"'
                )
        self.transforms = transforms_list

    def __len__(self) -> int:
        return len(self.transforms)

    def __getitem__(self, index: int | str) -> Transform:
        if isinstance(index, str):
            if not self._names:
                raise TypeError(
                    f"String indexing is not supported for {type(self).__name__}"
                    " instances created from a sequence"
                )
            if index not in self._names:
                raise KeyError(f'Transform name not found: "{index}"')
            return self.transforms[self._names[index]]
        return self.transforms[index]

    def __repr__(self) -> str:
        return f"{self.name}({self.transforms})"

    def _get_base_args(self) -> dict[str, object]:
        args = super()._get_base_args()
        args.pop("parse_input", None)
        return args

    def apply_transform(self, subject: Subject) -> Subject:
        for transform in self.transforms:
            subject = call_owned(transform, subject)
        return subject

    _plane_native_apply = apply_transform

    def is_invertible(self) -> bool:
        return all(t.is_invertible() for t in self.transforms)

    def inverse(self, warn: bool = True) -> Compose:
        transforms = []
        for transform in self.transforms:
            if transform.is_invertible():
                transforms.append(transform.inverse())
            elif warn:
                message = f"Skipping {transform.name} as it is not invertible"
                warnings.warn(message, RuntimeWarning, stacklevel=2)
        transforms.reverse()
        result = Compose(transforms, **self._get_base_args())
        if not transforms and warn:
            warnings.warn("No invertible transforms found", RuntimeWarning, stacklevel=2)
        return result


class OneOf(RandomTransform):
    _plane_one_of = True

    def __init__(self, transforms, **kwargs):
        super().__init__(parse_input=False, **kwargs)
        self.transforms_dict = self._get_transforms_dict(transforms)

    def _get_base_args(self) -> dict:
        args = super()._get_base_args()
        args.pop("parse_input", None)
        return args

    def apply_transform(self, subject: Subject) -> Subject:
        candidates = list(self.transforms_dict)
        index = draws.choose("OneOf", subject, self.transforms_dict.values())
        return call_owned(candidates[index], subject)

    _plane_native_apply = apply_transform

    def _get_transforms_dict(self, transforms) -> dict[Transform, float]:
        if isinstance(transforms, dict):
            transforms_dict = dict(transforms)
            self._normalize_probabilities(transforms_dict)
        else:
            try:
                p = 1 / len(transforms)
            except TypeError as e:
                raise ValueError(
                    f"Transforms argument must be a dictionary or a sequence, not {type(transforms)}"
                ) from e
            transforms_dict = dict.fromkeys(transforms, p)
        for transform in transforms_dict:
            if not isinstance(transform, Transform):
                raise ValueError(
                    f'All keys in transform_dict must be instances of Transform, not "{type(transform)}"'
                )
        return transforms_dict

    @staticmethod
    def _normalize_probabilities(transforms_dict: dict[Transform, float]) -> None:
        probabilities = np.array(list(transforms_dict.values()), dtype=float)
        if np.any(probabilities < 0):
            raise ValueError(
                f'Probabilities must be greater or equal to zero, not "{probabilities}"'
            )
        if np.all(probabilities == 0):
            raise ValueError(
                f'At least one probability must be greater than zero, but they are "{probabilities}"'
            )
        for transform, probability in transforms_dict.items():
            transforms_dict[transform] = probability / probabilities.sum()

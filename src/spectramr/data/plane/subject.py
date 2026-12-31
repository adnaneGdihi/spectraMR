"""``Subject`` over the Rust ``SubjectCore``: torchio's constructor, copy and history replay.

Item access, attribute mirroring, image queries, consistency checks, deep copy and pickling
are the core's; this class adds the constructor, ``copy`` (shallow, as the owner's) and the
history replay, which needs the transform classes by name.
"""

from __future__ import annotations

from collections.abc import Mapping

from spectramr.data.plane._native import native


def _subclasses(cls: type) -> set[type]:
    subclasses = set(cls.__subclasses__())
    return subclasses.union(*(_subclasses(c) for c in cls.__subclasses__()))


class Subject(native.SubjectCore):
    def __init__(self, *args: Mapping[str, object], **kwargs: object):
        if args:
            if len(args) == 1 and isinstance(args[0], Mapping):
                kwargs.update(args[0])
            else:
                raise ValueError("Only one dictionary as positional argument is allowed")
        super().__init__(**kwargs)
        if not self.get_images(intensity_only=False):
            raise TypeError("A subject without images cannot be created")
        self.update_attributes()
        self.applied_transforms: list = []
        #: Which names are one image, once ``image_names.record_names`` has read it.
        self.one_image: dict | None = None

    def __repr__(self) -> str:
        n = len(self.get_images(intensity_only=False))
        return f"{type(self).__name__}(Keys: {tuple(self.keys())}; images: {n})"

    def copy(self) -> Subject:
        """Shallow: the copy holds the same ``Image`` objects."""
        new = type(self)(dict(self))
        new.applied_transforms = list(self.applied_transforms)
        new._plane_draws = self._plane_draws
        new.one_image = self.one_image
        return new

    @property
    def history(self):
        return self.get_applied_transforms()

    def get_applied_transforms(self, ignore_intensity: bool = False, image_interpolation=None):
        from spectramr.data.plane.transform import IntensityTransform, Transform

        by_name = {cls.__name__: cls for cls in _subclasses(Transform)}
        transforms = []
        for name, arguments in self.applied_transforms:
            transform = by_name[name](**arguments)
            if ignore_intensity and isinstance(transform, IntensityTransform):
                continue
            if hasattr(transform, "image_interpolation") and image_interpolation is not None:
                transform.image_interpolation = transform.parse_interpolation(image_interpolation)
            transforms.append(transform)
        return transforms

    def get_composed_history(self, ignore_intensity: bool = False, image_interpolation=None):
        from spectramr.data.plane.compose import Compose

        return Compose(self.get_applied_transforms(ignore_intensity, image_interpolation))

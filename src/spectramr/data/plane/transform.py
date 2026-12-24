"""``Transform`` and its Spatial/Intensity/Random bases over the Rust ``TransformCore``.

The call protocol (probability, input kinds, ``keep``, copy, history, the 4-D check) is the
core's ``__call__``; the constructor, ``repr`` and the parameter helpers subclasses call are
here, with torchio's signatures. The type-agnostic helpers are
``stage_common/transform_params.py``; the mask helper is the plane's, since it checks the
plane's ``LabelMap``. Random draws go through :mod:`spectramr.data.plane.draws`.
"""

from __future__ import annotations

import copy
import functools
import warnings
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Sequence

from spectramr.data.plane import draws
from spectramr.data.plane._masks import get_mask_from_masking_method
from spectramr.data.plane._native import native
from spectramr.data.plane.image import Image, ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.stage_common import transform_params as tp

TypeKeys = Sequence[str] | None


class Transform(native.TransformCore, metaclass=ABCMeta):
    _parse_range = staticmethod(tp._parse_range)
    to_range = staticmethod(tp.to_range)
    parse_bounds = staticmethod(tp.parse_bounds)
    ones = staticmethod(tp.ones)
    mean = staticmethod(tp.mean)
    get_mask_from_anatomical_label = staticmethod(tp.get_mask_from_anatomical_label)
    _is_mask_callable = staticmethod(tp._is_mask_callable)
    parse_params = tp.parse_params
    get_mask_from_masking_method = get_mask_from_masking_method
    get_mask_from_bounds = tp.get_mask_from_bounds
    # Composites and random wrappers record the transforms they call, not themselves.
    _plane_records_history = True

    def __init__(
        self,
        p: float = 1,
        copy: bool = True,
        include: TypeKeys = None,
        exclude: TypeKeys = None,
        keys: TypeKeys = None,
        keep: dict[str, str] | None = None,
        parse_input: bool = True,
        label_keys: TypeKeys = None,
    ):
        self.probability = self.parse_probability(p)
        self.copy = copy
        if keys is not None:
            message = (
                'The "keys" argument is deprecated and will be removed in the'
                ' future. Use "include" instead'
            )
            warnings.warn(message, FutureWarning, stacklevel=2)
            include = keys
        self.include, self.exclude = self.parse_include_and_exclude_keys(
            include, exclude, label_keys
        )
        self.keep = keep
        self.parse_input = parse_input
        self.label_keys = label_keys
        self.args_names: list[str] = []

    def _plane_templates(self) -> dict[str, tuple[str, dict[str, object]]]:
        """Per history tag, the ``(name, arguments)`` a native stage's records start from; the
        stage fills in what it drew or computed."""
        return {self.name: (self.name, self._get_reproducing_arguments())}

    def _plane_select(self) -> dict[str, object]:
        return {"include": self.include, "exclude": self.exclude}

    @staticmethod
    def _plane_twins(*twins: Transform, tags: Sequence[str] = ()) -> dict:
        """The templates of the twins a stage records, tagged by name unless ``tags`` given."""
        names = tags or [t.name for t in twins]
        return {
            tag: (t.name, t._get_reproducing_arguments())
            for tag, t in zip(names, twins, strict=True)
        }

    def _plane_draw_probability(self, subject) -> float:
        return draws.uniform(f"{self.name}.p", subject, 1)[0]

    def __repr__(self) -> str:
        named = self._get_named_arguments()
        args = [f"{arg}={value}" for arg, value in named.items()]
        if getattr(self, "invert_transform", False):
            args.append("invert=True")
        return f"{self.name}({', '.join(args)})"

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def apply_transform(self, subject: Subject) -> Subject:
        raise NotImplementedError

    def _get_base_args(self) -> dict[str, object]:
        return {
            "copy": self.copy,
            "include": self.include,
            "exclude": self.exclude,
            "keep": self.keep,
            "parse_input": self.parse_input,
            "label_keys": self.label_keys,
        }

    def _get_named_arguments(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.args_names}

    def _get_reproducing_arguments(self) -> dict[str, object]:
        args: dict[str, object] = {
            "include": self.include,
            "exclude": self.exclude,
            "copy": self.copy,
        }
        args.update(self._get_named_arguments())
        return args

    def is_invertible(self) -> bool:
        return hasattr(self, "invert_transform")

    def inverse(self):
        if not self.is_invertible():
            raise RuntimeError(f"{self.name} is not invertible")
        new = copy.deepcopy(self)
        new.invert_transform = not self.invert_transform
        return new

    @staticmethod
    def parse_probability(probability: float) -> float:
        is_number = isinstance(probability, (int, float))
        if not (is_number and 0 <= probability <= 1):
            raise ValueError(f"Probability must be a number in [0, 1], not {probability}")
        return probability

    @staticmethod
    def parse_include_and_exclude_keys(
        include: TypeKeys, exclude: TypeKeys, label_keys: TypeKeys
    ) -> tuple[TypeKeys, TypeKeys]:
        if include is not None and exclude is not None:
            raise ValueError("Include and exclude cannot both be specified")
        Transform._validate_keys_sequence(include, "include")
        Transform._validate_keys_sequence(exclude, "exclude")
        Transform._validate_keys_sequence(label_keys, "label_keys")
        return include, exclude

    @staticmethod
    def _validate_keys_sequence(keys: TypeKeys, name: str) -> None:
        if keys is None:
            return
        if isinstance(keys, str):
            raise ValueError(f'"{name}" must be a sequence of strings, not a string "{keys}"')
        if not isinstance(keys, Iterable):
            raise ValueError(f'"{name}" must be a sequence of strings, not {type(keys)}')


class SpatialTransform(Transform):
    def get_images(self, subject: Subject) -> list[Image]:
        return subject.get_images(intensity_only=False, include=self.include, exclude=self.exclude)


class IntensityTransform(Transform):
    def get_images_dict(self, subject: Subject) -> dict[str, ScalarImage]:
        return subject.get_images_dict(
            intensity_only=True, include=self.include, exclude=self.exclude
        )

    def get_images(self, subject: Subject) -> list[ScalarImage]:
        return subject.get_images(intensity_only=True, include=self.include, exclude=self.exclude)

    @staticmethod
    def get_parameter(value, name: str):
        if isinstance(value, dict):
            return value[name]
        return value

    def arguments_are_dict(self) -> bool:
        are_dict = [isinstance(arg, dict) for arg in self._get_named_arguments().values()]
        if all(are_dict):
            return True
        if not any(are_dict):
            return False
        raise ValueError("Either all or none of the arguments must be dicts")


class RandomTransform(Transform):
    """Draws come from the plane's streams (:mod:`draws`), keyed per subject where one exists."""

    parse_degrees = tp.parse_degrees
    parse_translation = tp.parse_translation
    _plane_records_history = False

    @staticmethod
    def sample_uniform(a: float, b: float) -> float:
        return draws.uniform("sample_uniform", None, 1, a, b)[0]

    @staticmethod
    def sample_uniform_sextet(params) -> tuple[float, float, float]:
        u = draws.uniform("sample_uniform_sextet", None, 3)
        sx, sy, sz = (
            a + (b - a) * v
            for (a, b), v in zip(zip(params[::2], params[1::2], strict=True), u, strict=True)
        )
        return sx, sy, sz

    @staticmethod
    def _get_random_seed() -> int:
        return draws.below("random_seed", None, 2**31, 1)[0]


def per_image(value, f):
    """``f`` applied to a per-image value: to each entry of a dict, or to the one value."""
    return {k: f(v) for k, v in value.items()} if isinstance(value, dict) else f(value)


class NativeStage(Transform):
    """A shell whose ``apply_transform`` is the Rust stage its ``_plane_stage`` names.

    Listed first among the bases. The alias marks the shell copy-on-write for the core's
    ``__call__``; a subclass that overrides ``apply_transform`` loses the mark. A subclass of
    ``Transform`` (not a plain mixin) so ``copy.deepcopy`` reaches ``TransformCore.__new__`` safely.
    """

    def apply_transform(self, subject: Subject) -> Subject:
        return native.plane_stage_apply(self, subject)

    _plane_native_apply = apply_transform

    def _plane_options(self) -> dict[str, object]:
        """Every option the stage's build reads (``plane_stage_spec``), each from the attribute
        of the same name. A shell whose options are derived overrides this."""
        return {name: getattr(self, name) for name in _spec_names(self._plane_stage)}


@functools.cache
def _spec_names(stage: str) -> tuple[str, ...]:
    return tuple(name for name, _ in native.plane_stage_spec(stage))

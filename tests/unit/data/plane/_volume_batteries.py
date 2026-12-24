"""Input batteries for the torchio-API behaviours the plane must keep, and how an outcome is frozen.

``tests/unit/data/plane/volume_batteries.json`` holds torchio 1.2.1's outcome for each case id;
``test_volume_batteries.py`` replays the batteries on the plane and compares. The recorder is
``record_volume_batteries.py`` in the B2 scratch directory (needs torchio).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

#: (transform name, constructor kwargs): torchio raises on each; the message is the contract.
VALIDATION = [
    ("RandomAffine", {"center": "x"}),
    ("RandomAffine", {"default_pad_value": "max"}),
    ("RandomAffine", {"default_pad_label": "a"}),
    ("RandomAffine", {"image_interpolation": "foo"}),
    ("RandomAffine", {"scales": (1, 2, 3), "isotropic": True}),
    ("RandomAffine", {"scales": -1}),
    ("RandomAffine", {"degrees": (1, 2, 3, 4)}),
    ("RandomElasticDeformation", {"num_control_points": 3}),
    ("RandomElasticDeformation", {"num_control_points": (4, 7, 7)}),
    ("RandomElasticDeformation", {"max_displacement": -1}),
    ("RandomElasticDeformation", {"locked_borders": 3}),
    ("RandomElasticDeformation", {"image_interpolation": "foo"}),
    ("RandomFlip", {"axes": 3}),
    ("RandomFlip", {"axes": (0, 5)}),
    ("RandomFlip", {"axes": 1.5}),
    ("RandomFlip", {"flip_probability": 2}),
    ("RandomGhosting", {"axes": None}),
    ("RandomGhosting", {"axes": 3}),
    ("RandomGhosting", {"restore": 2}),
    ("RandomSpike", {"num_spikes": -1}),
    ("RandomSpike", {"num_spikes": 1.5}),
    ("RandomSpike", {"intensity": (3, 1)}),
    ("RandomNoise", {"std": -1}),
    ("RandomNoise", {"std": (0.5, 0.1)}),
    ("RandomBlur", {"std": -1}),
    ("RandomBlur", {"std": (1, 2, 3, 4)}),
    ("RandomBiasField", {"order": 1.5}),
    ("RandomBiasField", {"order": -1}),
    ("RandomGamma", {"log_gamma": (1, 0)}),
    ("RandomGamma", {"log_gamma": "a"}),
]

RANGES = [1, 0, 2.5, -1, (1, 2), (2, 1), (-3, 3), [0, 1], (1,), (1, 2, 3), "ab", None, (1, "a")]
CONSTRAINTS = [
    {},
    {"min_constraint": 0},
    {"max_constraint": 2},
    {"min_constraint": 1, "max_constraint": 5},
    {"type_constraint": int},
    {"type_constraint": float},
]
PARAMS = [
    1,
    0.5,
    (1, 2),
    [1, 2, 3],
    (1, 2, 3, 4, 5, 6),
    torch.tensor([1.0, 2.0]),
    torch.tensor([0.5, 0.1, 0.2]),
    np.array([1, 2, 3]),
    np.array(2.0),
    (1, 2, 3, 4),
    (),
    -1,
    (2, 1),
]
BOUNDS = [
    None,
    0,
    3,
    (1, 2, 3),
    [1, 2, 3, 4, 5, 6],
    (1, 2),
    (1, 2, 3, 4),
    -1,
    (1, -2, 3),
    1.5,
    "a",
    (),
]
METHODS = [
    None,
    "callable>5",
    "seg",
    "img",
    "left",
    "Right",
    "a",
    "S",
    "nope",
    1,
    (1, 2, 1),
    [1, 1, 2, 0, 1, 1],
    (1, 2),
    3.5,
    (1.5, 2, 3),
    -2,
]
AXES = ["Left", "right", "Anterior", "posterior", "Superior", "Inferior", "x"]


def freeze(value):
    """A JSON-safe, exact description of a value: tensors by dtype, shape and a hash of their bytes."""
    if isinstance(value, torch.Tensor):
        raw = value.contiguous().numpy().tobytes()
        return ["tensor", str(value.dtype), list(value.shape), hashlib.sha1(raw).hexdigest()]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [freeze(v) for v in value]]
    if isinstance(value, np.generic):
        return ["np", type(value).__name__, repr(value.item())]
    if isinstance(value, float):
        return ["float", repr(value)]
    return ["repr", type(value).__name__, repr(value)]


def outcome(fn, *args, **kwargs):
    try:
        return ["ok", freeze(fn(*args, **kwargs))]
    except Exception as err:  # the battery records the raise, whichever type
        return [type(err).__name__, str(err)]


def construct_outcome(lib, name, kwargs):
    return outcome(lambda: getattr(lib, name)(**kwargs) and None)


def helper_cases(transform_cls, random_cls, lib):
    """``{case id: thunk}`` for the parse and mask helpers of a ``Transform`` implementation."""

    class _Random(random_cls):
        def apply_transform(self, subject):
            return subject

    instance = _Random()
    data = torch.arange(4 * 6 * 8, dtype=torch.float32).reshape(1, 4, 6, 8)
    labels = (data % 3).to(torch.uint8)

    def subject():
        return lib.Subject(img=lib.ScalarImage(tensor=data), seg=lib.LabelMap(tensor=labels))

    cases = {}
    for i, rng in enumerate(RANGES):
        for j, constraint in enumerate(CONSTRAINTS):
            cases[f"range[{i}][{j}]"] = lambda r=rng, c=constraint: transform_cls._parse_range(
                r, "x", **c
            )
    cases["range_negative_single"] = lambda: transform_cls._parse_range(-1, "scales")
    for i, params in enumerate(PARAMS):
        for around in (None, 1.0):
            for make_ranges in (True, False):
                cases[f"params[{i}][{around}][{make_ranges}]"] = (
                    lambda p=params, a=around, m=make_ranges: instance.parse_params(
                        p, a, "p", make_ranges=m
                    )
                )
    for j, constraint in enumerate(CONSTRAINTS):
        for k, params in enumerate([1, (1, 2), (0, 1, 3)]):
            cases[f"params_constraint[{k}][{j}]"] = lambda p=params, c=constraint: (
                instance.parse_params(p, None, "p", **c)
            )
    cases["params_four_sequence"] = lambda: instance.parse_params((1, 2, 3, 4), None, "scales")
    for i, bounds in enumerate(BOUNDS):
        cases[f"bounds[{i}]"] = lambda b=bounds: transform_cls.parse_bounds(b)
    cases["bounds_numpy_ints"] = lambda: transform_cls.parse_bounds(np.array([1, 2, 3]))
    for i, method in enumerate(METHODS):
        resolved = (lambda t: t > 5) if method == "callable>5" else method
        for k, picked in enumerate([None, [1], [0, 2]]):
            cases[f"masking[{i}][{k}]"] = lambda m=resolved, p=picked: (
                instance.get_mask_from_masking_method(m, subject(), data, p)
            )
    for i, axis in enumerate(AXES):
        cases[f"anatomical[{i}]"] = lambda a=axis: transform_cls.get_mask_from_anatomical_label(
            a, torch.arange(5 * 7 * 9, dtype=torch.float32).reshape(1, 5, 7, 9)
        )
    cube = torch.arange(4 * 5 * 6, dtype=torch.float32).reshape(1, 4, 5, 6)
    cases["ones"] = lambda: transform_cls.ones(cube)
    cases["mean"] = lambda: transform_cls.mean(cube)
    for i, bounds in enumerate((1, (1, 2, 1), (1, 0, 1, 1, 0, 2))):
        cases[f"bounds_mask[{i}]"] = lambda b=bounds: instance.get_mask_from_bounds(b, cube)
    cases["mask_callable_len"] = lambda: transform_cls._is_mask_callable(len)
    cases["mask_callable_int"] = lambda: transform_cls._is_mask_callable(3)
    for i, value in enumerate([2, (1, 3), -1, (3, 1), (1, 2, 3)]):
        for name in ("parse_degrees", "parse_translation"):
            cases[f"{name}[{i}]"] = lambda n=name, v=value: getattr(instance, n)(v)
    return cases

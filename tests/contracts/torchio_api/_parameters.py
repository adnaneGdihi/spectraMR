"""The draws torchio made for each random golden case, frozen in ``torchio_frozen_parameters.json``.

An implementation that draws from its own streams (one exporting ``draw_scope``) cannot reproduce
torchio's random stream, so each random case is checked in two halves: the deterministic twin
run with torchio's frozen draws must reproduce the frozen output (``twin_tensors``), and the
implementation's own draw must be admissible (``ADMISSIBLE``, ``sampler_problems``).
Frozen per case: the transform history (twin name and arguments), every sampler location, and
the queue's (subject index, location) per patch.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from tests.contracts.torchio_api._output_cases import PATCH_QUEUE, SHAPE, _subject

PATH = Path(__file__).with_name("torchio_frozen_parameters.json")


def decode(value):
    if isinstance(value, dict) and set(value) == {"ndarray", "dtype"}:
        return np.array(value["ndarray"], dtype=value["dtype"])
    if isinstance(value, dict) and set(value) == {"tuple"}:
        return tuple(decode(v) for v in value["tuple"])
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def load() -> dict:
    return decode(json.loads(PATH.read_text())["cases"])


def draws_from_streams(tio) -> bool:
    return hasattr(getattr(tio, "_module", tio), "draw_scope")


def _patches(tio, sampler, subjects: list, locations) -> torch.Tensor:
    patches = [
        sampler.extract_patch(s, [int(v) for v in loc[:3]])
        for s, loc in zip(subjects, locations, strict=True)
    ]
    return torch.stack([p["image"].data for p in patches])


def twin_tensors(tio, case: str, frozen) -> list[torch.Tensor]:
    """What the case outputs when torchio's frozen draws are injected into ``tio``'s twins."""
    kind, *rest = case.split(":")
    if kind == "transform":
        out = _subject(tio)
        for name, arguments in frozen:
            out = getattr(tio.transforms, name)(**arguments)(out)
        return [out["image"].data, out["label"].data]
    if kind == "sampler":
        name, shape, patch, seed = rest
        shape = tuple(int(v) for v in shape.split("x"))
        patch = tuple(int(v) for v in patch.split("x"))
        subject = _subject(tio, shape, int(seed.removeprefix("seed")))
        sampler = tio.data.UniformSampler(patch)
        locations = torch.tensor(frozen, dtype=torch.int64)
        return [locations, _patches(tio, sampler, [subject] * len(frozen), frozen)]
    subjects = [_subject(tio, seed=int(index)) for index, _ in frozen]
    sampler = tio.data.UniformSampler(PATCH_QUEUE)
    return [_patches(tio, sampler, subjects, [loc for _, loc in frozen])]


def _values(v) -> list[float]:
    if isinstance(v, dict):
        return [x for u in v.values() for x in _values(u)]
    if isinstance(v, (list, tuple, np.ndarray)):
        return [float(x) for x in np.ravel(np.asarray(v, dtype=float))]
    return [float(v)]


def _within(low: float, high: float) -> Callable:
    return lambda v: all(low <= x <= high for x in _values(v))


def _resample_back_or_one_axis(target) -> bool:
    if len(target) == 2 and not np.isscalar(target[0]):
        return tuple(int(v) for v in target[0]) == SHAPE[1:]
    spacing = _values(target)
    return sorted(spacing)[:2] == [1.0, 1.0] and 1.5 <= max(spacing) <= 5.0


_GAMMA = _within(math.exp(-0.3), math.exp(0.3))
_FLIP = {"axes": lambda v: set(_values(v)) <= {0.0, 1.0, 2.0}}
_NOISE = {"mean": _within(0, 0), "std": _within(0, 0.25), "seed": lambda v: True}
#: case -> {twin name: {argument: predicate}}; a twin not listed is not an admissible draw.
ADMISSIBLE: dict[str, dict[str, dict[str, Callable]]] = {
    "RandomFlip": {"Flip": _FLIP},
    "RandomAffine": {
        "Affine": {
            "scales": _within(0.9, 1.1),
            "degrees": _within(-10, 10),
            "translation": _within(-2, 2),
        }
    },
    "RandomElasticDeformation": {"ElasticDeformation": {"control_points": _within(-2, 2)}},
    "RandomAnisotropy": {"Resample": {"target": _resample_back_or_one_axis}},
    "RandomNoise": {"Noise": {**_NOISE, "std": _within(0.01, 0.1)}},
    "RandomBlur": {"Blur": {"std": _within(0, 2)}},
    "RandomBiasField": {"BiasField": {"coefficients": _within(-0.5, 0.5), "order": _within(3, 3)}},
    "RandomGamma": {"Gamma": {"gamma": _GAMMA}},
    "RandomGhosting": {
        "Ghosting": {
            "num_ghosts": _within(4, 10),
            "axis": _within(0, 2),
            "intensity": _within(0.5, 1),
            "restore": lambda v: True,
        }
    },
    "RandomSpike": {"Spike": {"spikes_positions": _within(0, 1), "intensity": _within(-3, 3)}},
    "Compose": {
        "Flip": _FLIP,
        "Gamma": {"gamma": _GAMMA},
        "Crop": {"cropping": lambda v: True},
        "ZNormalization": {"masking_method": lambda v: v is None},
    },
    "OneOf": {"Noise": _NOISE, "Blur": {"std": _within(0, 2)}},
}
BASE_ARGUMENTS = {"include", "exclude", "copy"}


def history_problems(case: str, history) -> list[str]:
    allowed, problems = ADMISSIBLE[case.split(":")[1]], []
    for name, arguments in history:
        if name not in allowed:
            problems.append(f"{name} is not a draw of this case")
            continue
        for key, ok in allowed[name].items():
            if not ok(arguments[key]):
                problems.append(f"{name}.{key}={arguments[key]!r} is out of range")
    return problems


def sampler_problems(tio, subject, patches: list, patch: tuple, weighted: bool) -> list[str]:
    """Each patch lies inside the volume, is the crop at its location, and (weighted) is centred on
    a voxel of positive weight."""
    problems, shape = [], subject.spatial_shape
    for k, p in enumerate(patches):
        loc = [int(v) for v in p[tio.LOCATION]]
        ini, fin = loc[:3], loc[3:]
        if any(
            i < 0 or f > n or f - i != q for i, f, n, q in zip(ini, fin, shape, patch, strict=True)
        ):
            problems.append(f"patch {k} at {loc} is not a {patch} box inside {shape}")
            continue
        crop = subject["image"].data[:, ini[0] : fin[0], ini[1] : fin[1], ini[2] : fin[2]]
        if not torch.equal(p["image"].data, crop):
            problems.append(f"patch {k} is not the crop at its location {loc}")
        centre = [i + q // 2 for i, q in zip(ini, patch, strict=True)]
        if weighted and not subject["weight"].data[(0, *centre)] > 0:
            problems.append(f"patch {k} is centred on {centre}, a voxel of zero weight")
    return problems


def own_draw_problems(tio, case: str, cases: dict, frozen) -> list[str]:
    """Why the implementation's own draw for ``case`` is not one torchio could have made."""
    kind, *rest = case.split(":")
    if kind == "transform":
        history = cases[case](tio, history=True)
        problems = history_problems(case, history)
        own = cases[case](tio)
        replayed = twin_tensors(tio, case, history)
        if not all(torch.equal(a, b) for a, b in zip(own, replayed, strict=True)):
            problems.append("the output is not its twins replayed with its own draws")
        return problems
    if kind == "sampler":
        patch = tuple(int(v) for v in rest[2].split("x"))
        subject, patches = cases[case](tio, patches=True)
        return sampler_problems(tio, subject, patches, patch, rest[0] != "UniformSampler")
    problems = []
    for k, ((index, _), p) in enumerate(zip(frozen, cases[case](tio, patches=True), strict=True)):
        subject = _subject(tio, seed=int(index))
        problems += [
            f"patch {k}: {why}" for why in sampler_problems(tio, subject, [p], PATCH_QUEUE, False)
        ]
    return problems

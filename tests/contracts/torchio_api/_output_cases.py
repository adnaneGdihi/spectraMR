"""Seeded cases whose torchio outputs are frozen in ``torchio_output_goldens.json``.

Each case maps an implementation module to the tensors it produces. A fingerprint keeps the
shape, the dtype, two sums and 16 probe values: enough to catch a wrong axis, order, scale or
random stream, and tolerant of last-bit differences between CPU families. Integer tensors
(patch locations) are compared exactly.
"""

from collections.abc import Callable
from itertools import product

import numpy as np
import torch

SHAPE = (1, 24, 20, 16)
PROBES = 16
RTOL, ATOL = 1e-5, 1e-6


def _subject(tio, shape=SHAPE, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    image = torch.rand(shape, generator=g)
    return tio.Subject(
        image=tio.ScalarImage(tensor=image),
        label=tio.LabelMap(tensor=(image > 0.6).float()),
        weight=tio.LabelMap(tensor=(image > 0.3).float()),
    )


def _transform(build: Callable) -> Callable:
    def run(tio, history: bool = False):
        torch.manual_seed(11)
        out = build(tio)(_subject(tio))
        return out.applied_transforms if history else [out["image"].data, out["label"].data]

    return run


TRANSFORMS: dict[str, Callable] = {
    "Crop": lambda t: t.Crop((2, 3, 1, 2, 0, 4)),
    "Pad": lambda t: t.Pad((2, 3, 1, 2, 0, 4)),
    "Pad[reflect]": lambda t: t.Pad(3, padding_mode="reflect"),
    "CropOrPad": lambda t: t.CropOrPad((16, 28, 16)),
    "Resize": lambda t: t.Resize((12, 12, 8)),
    "Resample": lambda t: t.Resample(1.5),
    "ZNormalization": lambda t: t.ZNormalization(),
    "RescaleIntensity": lambda t: t.RescaleIntensity((0, 1), percentiles=(1, 99)),
    "RandomFlip": lambda t: t.RandomFlip(axes=(0, 1, 2), flip_probability=0.5),
    "RandomAffine": lambda t: t.RandomAffine(scales=0.1, degrees=10, translation=2),
    "RandomElasticDeformation": lambda t: t.RandomElasticDeformation(max_displacement=2),
    "RandomAnisotropy": lambda t: t.RandomAnisotropy(),
    "RandomNoise": lambda t: t.RandomNoise(std=(0.01, 0.1)),
    "RandomBlur": lambda t: t.RandomBlur(),
    "RandomBiasField": lambda t: t.RandomBiasField(),
    "RandomGamma": lambda t: t.RandomGamma(),
    "RandomGhosting": lambda t: t.RandomGhosting(),
    "RandomSpike": lambda t: t.RandomSpike(),
    "Compose": lambda t: t.Compose(
        [t.RandomFlip(axes=0), t.RandomGamma(), t.CropOrPad((16, 16, 16)), t.ZNormalization()]
    ),
    "OneOf": lambda t: t.OneOf({t.RandomNoise(): 0.5, t.RandomBlur(): 0.5}),
}

SAMPLERS = ("UniformSampler", "WeightedSampler", "LabelSampler")
VOLUMES = ((1, 24, 20, 16), (1, 17, 19, 9), (2, 16, 16, 16))
PATCHES = ((8, 8, 8), (5, 7, 3))
SEEDS = (0, 1)


def _sampler(name: str, shape: tuple, patch: tuple, seed: int) -> Callable:
    def run(tio, patches: bool = False):
        kind = getattr(tio.data, name)
        sampler = kind(patch) if name == "UniformSampler" else kind(patch, "weight")
        torch.manual_seed(seed)
        subject = _subject(tio, shape, seed)
        drawn = list(sampler(subject, 4))
        if patches:
            return subject, drawn
        patches = drawn
        locations = torch.stack([torch.as_tensor(p[tio.LOCATION]) for p in patches]).long()
        return [locations, torch.stack([p["image"].data for p in patches])]

    return run


def _grid(tio) -> list[torch.Tensor]:
    sampler = tio.data.GridSampler(_subject(tio), (8, 8, 8), patch_overlap=(4, 4, 4))
    aggregator = tio.data.GridAggregator(sampler, overlap_mode="hann")
    patches = [sampler[i] for i in range(len(sampler))]
    locations = torch.stack([torch.as_tensor(p[tio.LOCATION]) for p in patches]).long()
    aggregator.add_batch(torch.stack([p["image"].data for p in patches]), locations)
    return [locations, aggregator.get_output_tensor()]


PATCH_QUEUE = (8, 8, 8)


def _queue(tio, patches: bool = False):
    subjects = [_subject(tio, seed=s) for s in range(3)]
    torch.manual_seed(5)
    queue = tio.Queue(
        tio.SubjectsDataset(subjects),
        max_length=6,
        samples_per_volume=2,
        sampler=tio.data.UniformSampler(PATCH_QUEUE),
        num_workers=0,
        shuffle_subjects=False,
        shuffle_patches=False,
    )
    drawn = [queue[i] for i in range(6)]
    if patches:
        return drawn
    return [torch.stack([p["image"].data for p in drawn])]


CASES: dict[str, Callable] = {
    **{f"transform:{name}": _transform(build) for name, build in TRANSFORMS.items()},
    **{
        f"sampler:{name}:{'x'.join(map(str, shape))}:{'x'.join(map(str, patch))}:seed{seed}": (
            _sampler(name, shape, patch, seed)
        )
        for name, shape, patch, seed in product(SAMPLERS, VOLUMES, PATCHES, SEEDS)
    },
    "grid:sampler+aggregator": _grid,
    "queue:6 patches": _queue,
}


def fingerprint(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().reshape(-1).double()
    index = torch.linspace(0, flat.numel() - 1, min(PROBES, flat.numel())).long()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sum": flat.sum().item(),
        "abs_sum": flat.abs().sum().item(),
        "probes": flat[index].tolist(),
    }


def mismatch(got: dict, want: dict) -> str | None:
    """Why ``got`` is not ``want``, or ``None``. Integer tensors must match exactly."""
    if got["shape"] != want["shape"] or got["dtype"] != want["dtype"]:
        return f"shape/dtype {got['shape']} {got['dtype']} != {want['shape']} {want['dtype']}"
    exact = "int" in want["dtype"]
    for key in ("sum", "abs_sum", "probes"):
        a, b = np.asarray(got[key]), np.asarray(want[key])
        scale = max(1.0, float(np.prod(want["shape"]))) if key != "probes" else 1.0
        if not (np.array_equal(a, b) if exact else np.allclose(a, b, rtol=RTOL, atol=ATOL * scale)):
            return f"{key} differs by up to {np.abs(a - b).max():.3g}"
    return None

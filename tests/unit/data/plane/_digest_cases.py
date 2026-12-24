"""The cases behind ``test_bitwise_digests``: every stock op family (several scopes, ``p``,
``include``/``exclude``, errors, a chain) and the bench chains through the loader and the queue."""

from __future__ import annotations

import numpy as np


def double(x):
    return x * 2


def families(T) -> dict[str, list]:
    return {
        "crop_pad": [
            lambda: T.Crop(1), lambda: T.Crop((1, 2, 0, 1, 2, 0), include=["t1", "seg"]),
            lambda: T.Pad(2), lambda: T.Pad((1, 0, 2, 1, 0, 3), padding_mode="reflect"),
            lambda: T.Pad(1, padding_mode=3.5, exclude=["u8"]),
            lambda: T.Pad(2, padding_mode="edge"),
            lambda: T.Pad((0, 1, 1, 0, 2, 2), padding_mode="symmetric", p=0.5),
            lambda: T.CropOrPad((20, 18, 14)), lambda: T.CropOrPad((30, 10, 20), location="random"),
            lambda: T.CropOrPad((20, 26, 14), only_pad=True),
            lambda: T.CropOrPad((20, 26, 14), only_crop=True),
            lambda: T.CropOrPad(16, mask_name="seg"), lambda: T.CropOrPad(mask_name="seg", labels=[1]),
            lambda: T.CropOrPad((40, 40, 40), units="mm", padding_mode="edge"),
            lambda: T.CropOrPad((22, 21, 15), location="random", p=0.6),
            lambda: T.Compose([T.Pad(1, p=0.5), T.Crop(1, p=0.5)]),
        ],
        "gamma_bias": [
            lambda: T.Gamma(0.7, include=["t1", "t2", "u8"]),
            lambda: T.Gamma({"t1": [0.5, 1.5], "t2": 2.0, "u8": 0.9}),
            lambda: T.RandomGamma(), lambda: T.RandomGamma((-0.5, 0.2), p=0.6, exclude=["u8"]),
            lambda: T.BiasField(coefficients=[0.1] * 10, order=2),
            lambda: T.RandomBiasField(),
            lambda: T.RandomBiasField(0.3, order=2, include=["t2", "u8"], p=0.7),
        ],
        "filters": [
            lambda: T.Blur(1.0, include=["t1", "t2"]), lambda: T.Blur((0.5, 1, 2), include=["t1"]),
            lambda: T.RandomBlur(include=["t1", "t2"]),
            lambda: T.RandomBlur((0, 1, 0, 2, 0, 3), p=0.5, include=["t2"]),
            lambda: T.RescaleIntensity(), lambda: T.RescaleIntensity((-1, 1), percentiles=(1, 99)),
            lambda: T.RescaleIntensity(in_min_max=(0, 50), include=["t1"]),
            lambda: T.RescaleIntensity(masking_method="seg"),
            lambda: T.RescaleIntensity(masking_method=lambda x: x > 50),
        ],
        "resample": [
            lambda: T.Resample(1.5), lambda: T.Resample((1, 2, 1), image_interpolation="nearest"),
            lambda: T.Resample("t2"), lambda: T.Resample(2, antialias=True, include=["t1", "seg"]),
            lambda: T.Resample(1.3, scalars_only=True, image_interpolation="bspline"),
            lambda: T.Resize((16, 16, 12)), lambda: T.Resize((13, -1, 7)),
            lambda: T.RandomAnisotropy(),
            lambda: T.RandomAnisotropy(axes=(1, 2), downsampling=(2, 3), p=0.5),
            lambda: T.RandomAnisotropy(scalars_only=False, image_interpolation="nearest"),
        ],
        "warp": [
            lambda: T.Affine(scales=(1.1, 0.9, 1), degrees=(5, 0, 10), translation=(1, 2, 0)),
            lambda: T.Affine(
                scales=1.05, degrees=3, translation=1, center="origin", default_pad_value=2.5
            ),
            lambda: T.RandomAffine(),
            lambda: T.RandomAffine(isotropic=True, default_pad_value="mean", center="origin"),
            lambda: T.RandomAffine(
                default_pad_value="otsu", p=0.6, translation=(2, 4), image_interpolation="nearest"
            ),
            lambda: T.RandomElasticDeformation(max_displacement=2),
            lambda: T.RandomElasticDeformation(
                num_control_points=(5, 6, 7), max_displacement=(1, 2, 0), locked_borders=1
            ),
            lambda: T.RandomElasticDeformation(max_displacement=20, p=0.5),
        ],
        "artifacts": [
            lambda: T.Ghosting(4, 1, 0.5, None), lambda: T.Ghosting(3, 0, 0.8, 0.2, include=["t2"]),
            lambda: T.RandomGhosting(),
            lambda: T.RandomGhosting(axes=(0, 2), restore=(0, 0.5), p=0.6),
            lambda: T.RandomGhosting(num_ghosts=(0, 2), intensity=(0, 0.5)),
            lambda: T.Spike(np.array([[0.1, 0.2, 0.3], [0.5, 0.5, 0.9]]), 1.5),
            lambda: T.RandomSpike(), lambda: T.RandomSpike(num_spikes=(0, 3), intensity=(-1, 2), p=0.7),
        ],
    }  # fmt: skip


def op_cases(T) -> dict:
    return {
        "bench": lambda: T.Compose(
            [T.RandomFlip(axes=(0, 1, 2)), T.ZNormalization(), T.RandomNoise(std=0.1)]
        ),
        "p_incl": lambda: T.Compose([
            T.RandomFlip(axes=(0, 1, 2), p=0.5),
            T.RandomNoise(p=0.7, include=["t1"]),
            T.RandomGamma(p=0.6),
            T.ZNormalization(exclude=["t2"]),
        ]),
        "oneof": lambda: T.Compose(
            [T.OneOf({T.RandomNoise(): 0.5, T.RandomFlip(axes=(0, 1)): 0.5}), T.RandomGamma()],
            p=0.8,
        ),
        "wide": lambda: T.Compose([
            T.RandomBiasField(), T.RandomBlur(), T.RandomGhosting(), T.RandomSpike(),
            T.RescaleIntensity(percentiles=(1, 99)), T.CropOrPad((20, 18, 14), location="random"),
            T.Pad(2), T.Crop(1), T.RandomAffine(), T.RandomElasticDeformation(max_displacement=2),
            T.RandomAnisotropy(), T.Resize((16, 16, 12)), T.Resample(1.5),
        ]),
        "lambda_mid": lambda: T.Compose(
            [T.RandomFlip(axes=(0, 1, 2)), T.Lambda(double), T.RandomNoise(std=0.1)]
        ),
        "single_noise": lambda: T.RandomNoise(std=0.2),
        "single_flip_p": lambda: T.RandomFlip(axes=(0, 1, 2), p=0.5),
    }  # fmt: skip


def chain(T, with_lambda: bool):
    ops = [T.RandomFlip(axes=(0, 1, 2)), T.ZNormalization(), T.RandomNoise(std=0.1)]
    if with_lambda:
        ops.insert(1, T.Lambda(double))
    return T.Compose(ops)

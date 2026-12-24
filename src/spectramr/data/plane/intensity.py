"""``ZNormalization``, ``Gamma``/``RandomGamma``, ``BiasField``/``RandomBiasField``,
``Noise``/``RandomNoise`` on the plane: the owner's dtype rules, Rust stages
(``transforms::stage::{intensity,gamma_bias}``) doing the draws, the voxel work and the records.
``RandomGamma`` maps its log-gamma draws through libm's ``exp`` (``math.exp`` here).

Dtypes follow the owner, promoted in Rust from the stored dtype: z-normalisation and gamma work
in float32 (``tensor.float()``); bias field and noise keep float32 / float64 and promote other
real dtypes to float32, as torch's ``data * field`` / ``data + noise`` do. Complex data is
refused by name.
``Noise`` draws its field in Rust from the Philox stream keyed by ``seed``, one float32 standard
normal per voxel, without a field tensor or torch's generator: the owner's distribution, not its
samples. The random wrappers draw
their parameters from the plane's streams (:mod:`spectramr.data.plane.draws`) and record the
deterministic twin with those parameters in the history, as the owner does.
"""

from __future__ import annotations

import math

import torch

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import (
    IntensityTransform,
    NativeStage,
    RandomTransform,
    per_image,
)
from spectramr.data.stage_common import volume_args as va
from spectramr.data.stage_common import volume_ops as ops

_WIDE = 2**64 - 1


def _wide(v):
    """``int(v) & (2**64 - 1)``, as text above ``2**63``: a plane int is 64-bit signed."""
    i = int(v) & _WIDE
    return i if i < 2**63 else str(i)


class ZNormalization(IntensityTransform):
    """torchio's z-score. Two keywords beyond torchio's, taken through ``kwargs`` so the
    signature stays torchio's: ``zero_std`` (``"refuse"``, the default, raises on a constant
    image; ``"add_eps"`` divides by ``std + eps``, so it becomes zeros) and its ``eps``."""

    _plane_stage = "ZNormalization"

    def __init__(self, masking_method=None, **kwargs):
        self.zero_std = kwargs.pop("zero_std", "refuse")
        self.eps = kwargs.pop("eps", None)
        super().__init__(**kwargs)
        self.masking_method = masking_method
        self.args_names = ["masking_method"]
        if (self.zero_std, self.eps) != ("refuse", None):
            self.args_names += ["zero_std", "eps"]

    def _plane_options(self) -> dict[str, object]:
        eps = {} if self.eps is None else {"eps": self.eps}
        return {
            "masked": self.masking_method is not None,
            "zero_std": self.zero_std,
            **eps,
            **self._plane_select(),
        }

    def apply_transform(self, subject: Subject) -> Subject:
        masks = None
        if self.masking_method is not None:
            masks = {
                name: torch.as_tensor(
                    self.get_mask_from_masking_method(self.masking_method, subject, image.data)
                ).to(torch.bool)
                for name, image in self.get_images_dict(subject).items()
            }
        return native.plane_stage_apply(self, subject, {"masks": masks})

    _plane_native_apply = apply_transform


power = ops.power


class Gamma(NativeStage, IntensityTransform):
    _plane_stage = "Gamma"

    def __init__(self, gamma, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.args_names = ["gamma"]
        self.invert_transform = False

    def _plane_options(self) -> dict[str, object]:
        return {
            "gamma": self.gamma,
            "invert": bool(self.invert_transform),
            **self._plane_select(),
        }


class RandomGamma(NativeStage, RandomTransform, IntensityTransform):
    _plane_stage = "RandomGamma"

    def __init__(self, log_gamma: float | tuple[float, float] = (-0.3, 0.3), **kwargs):
        super().__init__(**kwargs)
        self.log_gamma_range = self._parse_range(log_gamma, "log_gamma")

    def _plane_options(self) -> dict[str, object]:
        return {
            "log_gamma_range": self.log_gamma_range,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        return self._plane_twins(Gamma({}, **self._get_base_args()))

    def get_params(self, log_gamma_range, subject=None, channels: int = 1) -> list[float]:
        drawn = draws.uniform("RandomGamma", subject, channels, *log_gamma_range)
        return [math.exp(v) for v in drawn]


class BiasField(NativeStage, IntensityTransform):
    _plane_stage = "BiasField"
    arguments_are_dict = ops.arguments_are_dict
    generate_bias_field = staticmethod(ops.generate_bias_field)

    def __init__(self, coefficients, order, **kwargs):
        super().__init__(**kwargs)
        self.coefficients = coefficients
        self.order = order
        self.invert_transform = False
        self.args_names = ["coefficients", "order"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "coefficients": self.coefficients,
            "order": per_image(self.order, int),
            "invert": bool(self.invert_transform),
            **self._plane_select(),
        }


class RandomBiasField(NativeStage, RandomTransform, IntensityTransform):
    _plane_stage = "RandomBiasField"

    def __init__(self, coefficients: float | tuple[float, float] = 0.5, order: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.coefficients_range = self._parse_range(coefficients, "coefficients_range")
        self.order = va._parse_order(order)

    def _plane_options(self) -> dict[str, object]:
        return {
            "coefficients_range": self.coefficients_range,
            "order": self.order,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        return self._plane_twins(BiasField({}, {}, **self._get_base_args()))

    def get_params(self, order: int, coefficients_range, subject=None) -> list[float]:
        n = (order + 1) * (order + 2) * (order + 3) // 6
        return draws.uniform("RandomBiasField", subject, n, *coefficients_range)


class Noise(NativeStage, IntensityTransform):
    _plane_stage = "Noise"

    def __init__(self, mean, std, seed, **kwargs):
        super().__init__(**kwargs)
        self.noise_mean = mean
        self.noise_std = std
        self.seed = seed
        self.invert_transform = False
        self.args_names = ["mean", "std", "seed"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "mean": per_image(self.noise_mean, float),
            "std": per_image(self.noise_std, float),
            "seed": per_image(self.seed, _wide),
            "invert": bool(self.invert_transform),
            **self._plane_select(),
        }

    def _get_named_arguments(self) -> dict[str, object]:
        return {"mean": self.noise_mean, "std": self.noise_std, "seed": self.seed}


class RandomNoise(NativeStage, RandomTransform, IntensityTransform):
    _plane_stage = "RandomNoise"

    def __init__(
        self,
        mean: float | tuple[float, float] = 0,
        std: float | tuple[float, float] = (0, 0.25),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mean_range = self._parse_range(mean, "mean")
        self.std_range = self._parse_range(std, "std", min_constraint=0)

    def _plane_options(self) -> dict[str, object]:
        return {
            "mean_range": self.mean_range,
            "std_range": self.std_range,
            "record": bool(self.parse_input),
            **self._plane_select(),
        }

    def _plane_templates(self) -> dict:
        return self._plane_twins(Noise(0, 0, 0, **self._get_base_args()))

    def get_params(self, mean_range, std_range, subject=None) -> tuple[float, float, int]:
        (mean,) = draws.uniform("RandomNoise.mean", subject, 1, *mean_range)
        (std,) = draws.uniform("RandomNoise.std", subject, 1, *std_range)
        return mean, std, draws.below("RandomNoise.seed", subject, 2**31, 1)[0]

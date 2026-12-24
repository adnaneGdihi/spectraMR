"""``RandomBrightness``, ``RandomContrast``, ``RandomRicianNoise`` (``transforms::project::
intensity_aug``) and ``RandomMotionBlur`` (``transforms::project::motion_blur``) as Rust stages.

The owners draw from torch's global generator; here each draw comes from the stage's stream in
the active ``draw_scope``, equal in distribution only. ``RandomMotionBlur``'s direction, which
the owner draws once in ``__init__``, is drawn from the scope's root and the instance's key, so
it is fixed for every sample, pass and worker of a run and differs between instances. The key is
a construction-order counter (as the owner's draw follows construction order); pickles keep it.
"""

from __future__ import annotations

import itertools

from spectramr.data.plane.transform import IntensityTransform, NativeStage

_INSTANCES = itertools.count()


class RandomBrightness(NativeStage, IntensityTransform):
    _plane_stage = "RandomBrightness"

    def __init__(self, brightness_range: tuple[float, float], p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.brightness_range = brightness_range


class RandomContrast(NativeStage, IntensityTransform):
    _plane_stage = "RandomContrast"

    def __init__(self, contrast_range: tuple[float, float], p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.contrast_range = contrast_range


class RandomRicianNoise(NativeStage, IntensityTransform):
    _plane_stage = "RandomRicianNoise"

    def __init__(self, noise_level: float, p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.noise_level = noise_level


class RandomMotionBlur(NativeStage, IntensityTransform):
    _plane_stage = "RandomMotionBlur"

    def __init__(
        self, motion_intensity: float, blur_kernel_size: int = 5, p: float = 1.0, **kwargs
    ):
        super().__init__(p=p, **kwargs)
        self.motion_intensity = motion_intensity
        self.blur_kernel_size = blur_kernel_size
        self.instance_key = str(next(_INSTANCES))

"""torchio's container and transform API on the Rust core: ``import spectramr.data.plane as tio``.

``Image``/``Subject`` are dicts whose data are torch tensors over Rust-allocated buffers; the
stock transforms move voxels in Rust with the GIL released. Random operations draw from named
Philox streams inside a :func:`draw_scope` and raise outside one.
The extension is required: importing this package without it raises ImportError.
"""

from types import SimpleNamespace

from spectramr.data.plane.affine import Affine, RandomAffine
from spectramr.data.plane.artifacts import (  # noqa: F401  (deterministic twins, in transforms)
    Ghosting,
    RandomGhosting,
    RandomSpike,
    Spike,
)
from spectramr.data.plane.compose import Compose, OneOf
from spectramr.data.plane.constants import DATA, LOCATION
from spectramr.data.plane.crop_or_pad import CropOrPad
from spectramr.data.plane.draws import draw_scope  # noqa: F401
from spectramr.data.plane.elastic import ElasticDeformation, RandomElasticDeformation
from spectramr.data.plane.filters import Blur, RandomBlur, RescaleIntensity  # noqa: F401
from spectramr.data.plane.grid import GridAggregator, GridSampler
from spectramr.data.plane.image import Image, LabelMap, ScalarImage
from spectramr.data.plane.intensity import (  # noqa: F401  (deterministic twins, in transforms)
    BiasField,
    Gamma,
    Noise,
    RandomBiasField,
    RandomGamma,
    RandomNoise,
    ZNormalization,
)
from spectramr.data.plane.loader import SubjectsDataset, SubjectsLoader
from spectramr.data.plane.misc import Lambda
from spectramr.data.plane.queue import Queue
from spectramr.data.plane.resample import RandomAnisotropy, Resample, Resize
from spectramr.data.plane.samplers import PatchSampler, UniformSampler
from spectramr.data.plane.spatial import Crop, Flip, Pad, RandomFlip
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import (  # noqa: F401  (RandomTransform is in transforms)
    IntensityTransform,
    RandomTransform,
    SpatialTransform,
    Transform,
)
from spectramr.data.plane.weighted_samplers import LabelSampler, WeightedSampler

_TRANSFORM_NAMES = [
    "Affine",
    "Compose",
    "Crop",
    "CropOrPad",
    "ElasticDeformation",
    "Flip",
    "IntensityTransform",
    "Lambda",
    "OneOf",
    "Pad",
    "RandomAffine",
    "RandomAnisotropy",
    "RandomBiasField",
    "RandomBlur",
    "RandomElasticDeformation",
    "RandomFlip",
    "RandomGamma",
    "RandomGhosting",
    "RandomNoise",
    "RandomSpike",
    "RandomTransform",
    "Resample",
    "RescaleIntensity",
    "Resize",
    "SpatialTransform",
    "Transform",
    "ZNormalization",
    "BiasField",
    "Blur",
    "Gamma",
    "Ghosting",
    "Noise",
    "Spike",
]
_DATA_NAMES = [
    "GridAggregator",
    "GridSampler",
    "LabelSampler",
    "PatchSampler",
    "Queue",
    "SubjectsDataset",
    "SubjectsLoader",
    "UniformSampler",
    "WeightedSampler",
]
transforms = SimpleNamespace(**{name: globals()[name] for name in _TRANSFORM_NAMES})
data = SimpleNamespace(**{name: globals()[name] for name in _DATA_NAMES})

__all__ = [
    "DATA",
    "LOCATION",
    "Affine",
    "Compose",
    "Crop",
    "CropOrPad",
    "ElasticDeformation",
    "Flip",
    "GridAggregator",
    "GridSampler",
    "Image",
    "IntensityTransform",
    "LabelMap",
    "LabelSampler",
    "Lambda",
    "OneOf",
    "Pad",
    "PatchSampler",
    "Queue",
    "RandomAffine",
    "RandomAnisotropy",
    "RandomBiasField",
    "RandomBlur",
    "RandomElasticDeformation",
    "RandomFlip",
    "RandomGamma",
    "RandomGhosting",
    "RandomNoise",
    "RandomSpike",
    "Resample",
    "RescaleIntensity",
    "Resize",
    "ScalarImage",
    "SpatialTransform",
    "Subject",
    "SubjectsDataset",
    "SubjectsLoader",
    "Transform",
    "UniformSampler",
    "WeightedSampler",
    "ZNormalization",
    "data",
    "transforms",
]

"""Contract suite: the torchio behaviours this code base relies on, written as specifications.

Every test runs against each implementation in ``IMPLEMENTATIONS``: by default the plane
(``spectramr.data.plane``), the only production implementation; ``TORCHIO_CONTRACT_IMPLS`` points
the suite at the planted-defect modules. The goldens were frozen from torchio 1.2.1. A name the
implementation lacks fails; a gap is reported, never skipped or xfailed.

``PHASE`` lists every torchio name the contract covers, with the plan phase that delivered it.
"""

import contextlib
import importlib
import os

import pytest

PLANE = "spectramr.data.plane"
IMPLEMENTATIONS = tuple(os.environ.get("TORCHIO_CONTRACT_IMPLS", PLANE).split(","))
CURRENT_PHASE = 3

PHASE = {
    **dict.fromkeys(("Subject", "Image", "ScalarImage", "LabelMap", "DATA", "LOCATION"), 1),
    **dict.fromkeys(
        (
            "Transform",
            "SpatialTransform",
            "IntensityTransform",
            "Compose",
            "OneOf",
            "Resample",
            "Lambda",
            "RescaleIntensity",
            "CropOrPad",
            "Crop",
            "Pad",
            "Resize",
            "ZNormalization",
            "RandomNoise",
            "Flip",
            "Affine",
            "ElasticDeformation",
            "RandomGhosting",
            "RandomSpike",
            "RandomAnisotropy",
            "RandomFlip",
            "RandomAffine",
            "RandomElasticDeformation",
            "RandomGamma",
            "RandomBiasField",
            "RandomBlur",
            "transforms",
        ),
        2,
    ),
    **dict.fromkeys(
        (
            "SubjectsDataset",
            "SubjectsLoader",
            "Queue",
            "UniformSampler",
            "WeightedSampler",
            "LabelSampler",
            "PatchSampler",
            "GridSampler",
            "GridAggregator",
            "data",
        ),
        3,
    ),
}


@pytest.fixture(autouse=True)
def _plane_draw_scope():
    """An implementation drawing from its own streams (it exports ``draw_scope``) draws only
    inside a seeded scope, which its loader opens; each test gets one per such implementation."""
    with contextlib.ExitStack() as scopes:
        for name in IMPLEMENTATIONS:
            try:
                module = importlib.import_module(name)
            except ImportError:
                continue
            if hasattr(module, "draw_scope"):
                scopes.enter_context(module.draw_scope("contract", seed=11))
        yield


@pytest.fixture(params=IMPLEMENTATIONS)
def tio(request):
    return importlib.import_module(request.param)

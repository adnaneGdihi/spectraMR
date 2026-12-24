"""The twin arm's ``patches`` section (``plane_spec/twin_patches.py``); the digest, refusals and
sections built from it are tested through ``build.patches_section`` in ``test_build.py``."""

import dataclasses

import pytest

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.patch_plan import plan_patch
from spectramr.data.plane_spec.twin_patches import loader_patch, twin_patches
from tests.unit.data.plane_spec._settings import make_settings

TWIN = {
    "physics__digital_twin__enabled": True,
    "data__sampling__patch_size": [32, 32, 1],
    "data__sampling__slice_size": [64, 48],
}


def test_the_loader_patch_is_the_slice_of_a_twin_and_the_declared_patch_otherwise():
    assert loader_patch({"plan": {"patch_size": [32, 32, 1]}, "loader_patch": [64, 48, 1]}) == (
        64,
        48,
        1,
    )
    assert loader_patch({"plan": {"patch_size": [32, 32, 1]}}) == (32, 32, 1)


def test_a_director_plan_that_disagrees_with_the_declared_slice_is_refused_by_name():
    settings = make_settings(**TWIN)
    planned = plan_patch(settings.data.sampling, twin=True)
    twin_patches(settings, settings.data.sampling, planned)
    other = dataclasses.replace(planned, loader_patch=(80, 48, 1))
    with pytest.raises(PlaneRefused, match="director planned") as err:
        twin_patches(settings, settings.data.sampling, other)
    assert (err.value.area, err.value.kind, err.value.option) == (
        "patches",
        "digital_twin",
        "slice_size",
    )

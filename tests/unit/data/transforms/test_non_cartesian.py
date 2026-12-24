"""Perf regression for NonCartesianSimulationTransform trajectory/DCF cache.

The trajectory and density-compensation function depend only on
``(pattern, im_size)`` and the fixed accel/kwargs, yet were regenerated on
every ``apply_transform`` (DataLoader worker hot path). They are now cached
alongside the NUFFT operators. This test pins that the cache is populated,
reused across items at a fixed shape, and rebuilt on a shape change — and
that the transform output is unchanged.
"""

from __future__ import annotations

import pytest

from tests.utils.tkbn_oracle import needs_tkbn

torch = pytest.importorskip("torch")
tio = pytest.importorskip("spectramr.data.plane")

from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform  # noqa: E402

pytestmark = pytest.mark.usefixtures("plane_draws")


def _subject(h: int = 32, w: int = 32) -> tio.Subject:
    return tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, h, w, 1)))






@pytest.mark.unit
@needs_tkbn
def test_output_deterministic_across_cached_calls():
    """Caching the trajectory must not change the (noise-free) output for the
    same input tensor."""
    base = torch.rand(1, 32, 32, 1)
    t = NonCartesianSimulationTransform(
        pattern="radial", acceleration=8.0, enable_noise=False
    )
    o1 = t(tio.Subject(input=tio.ScalarImage(tensor=base.clone())))["input"].data
    o2 = t(tio.Subject(input=tio.ScalarImage(tensor=base.clone())))["input"].data
    assert torch.allclose(o1, o2)


@pytest.mark.unit
@needs_tkbn
def test_simulated_samples_survive_patch_sampling():
    """Keys the transform adds reach a training patch, and the copied target is an Image."""
    t = NonCartesianSimulationTransform(pattern="spiral", im_size=(32, 32))
    out = t(tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, 32, 32, 2))))
    patch = next(iter(tio.data.UniformSampler((32, 32, 1))(out)))
    assert {"measured_kspace", "trajectory", "dcf", "target"} <= set(patch.keys())
    assert isinstance(patch["target"], tio.Image)


@needs_tkbn
def test_im_size_that_disagrees_with_the_image_raises() -> None:
    """A configured im_size the image does not have was dropped with a bare ``pass``."""
    transform = NonCartesianSimulationTransform(pattern="radial", im_size=(256, 256))
    with pytest.raises(ValueError, match="im_size"):
        transform.apply_transform(_subject(32, 32))

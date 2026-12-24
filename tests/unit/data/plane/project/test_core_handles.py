"""``handle_of`` (``py/classes/core_handles.rs``): each shell's native core converts to the Rust
value a stage option reads, a disabled cache to nothing, and any other object is refused by the
option's name."""

from __future__ import annotations

import pytest

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._parity_bindings import parity_only

pytestmark = parity_only("plane_core_kind", owner="crates/spectramr_io/src/py/classes/core_handles.rs")


@pytest.mark.parametrize(
    ("make", "attr", "held"),
    [
        (lambda: P.NonCartesianSimulationTransform(), "_native_core", "Acquisitions"),
        (lambda: P.PhysicsInformedMasking(mask_direction="y"), "_native_mask", "LoaderMask"),
        (lambda: P.ESPIRiTSensitivityTransform(), "_native_cache", "MapCache"),
        (
            lambda: P.MRFSpiralTrajectorySimulation(
                schedule="golden_angle", n_timepoints=20, seed=3, frames_per_input=6
            ),
            "_native_core",
            "SpiralWindows",
        ),
    ],
)
def test_each_shell_core_is_the_rust_value_its_stage_reads(make, attr, held):
    assert native.plane_core_kind(getattr(make(), attr)) == held


def test_a_disabled_cache_is_no_handle():
    train = P.ESPIRiTSensitivityTransform(loader_chain="TRAIN")
    assert native.plane_core_kind(train._native_cache) is None


@pytest.mark.parametrize("planted", [object(), 3, "core", None.__class__])
def test_an_object_that_is_no_core_is_refused_by_the_option_name(planted):
    name = type(planted).__name__
    with pytest.raises(TypeError, match=rf"^option core: a {name} is no core handle$"):
        native.plane_core_kind(planted)

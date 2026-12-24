"""The unrolled-baseline builders: reachable from a cold import, and refusing a wrong seat."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from spectramr.models.generators.backbone_builders import BackboneBuildContext, build_backbone
from spectramr.models.generators.e2e_varnet_backbone import E2EVarNetBackbone
from spectramr.models.generators.modl_backbone import ModlBackbone
from spectramr.models.generators.unrolled_backbone_builders import unrolled_seat_defects

NAMES = ["e2e_varnet", "modl"]


def _ctx(**kw) -> BackboneBuildContext:
    return BackboneBuildContext(
        in_channels=8,
        out_channels=8,
        features=(8,),
        img_size=(16, 16),
        feature_domain="image",
        **kw,
    )


def test_reachable_from_a_cold_import_of_the_registry_alone() -> None:
    """Registered is not reachable: a same-process test may have imported the module itself."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spectramr.models.generators.backbone_builders as b;"
            "print({'e2e_varnet','modl'} <= set(b.registered_backbone_names()))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"


@pytest.mark.parametrize(
    ("name", "cls"), [("e2e_varnet", E2EVarNetBackbone), ("modl", ModlBackbone)]
)
def test_the_defaults_build(name: str, cls: type) -> None:
    assert isinstance(build_backbone(name, _ctx()), cls)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"feature_domain": "kspace"}, "force_pure_kspace: false"),
        ({"in_channels": 16}, "condition_with_smaps: false"),
        ({"geometry_channels": 2}, "kspace_geometry_planes: \\[\\]"),
    ],
)
def test_a_wrong_seat_raises_at_build(name: str, change: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_backbone(name, dataclasses.replace(_ctx(), **change))


@pytest.mark.parametrize("name", NAMES)
def test_the_seat_rules_pass_on_the_declared_seat(name: str) -> None:
    seat = {"force_pure_kspace": False, "condition_with_smaps": False, "kspace_geometry_planes": []}
    assert unrolled_seat_defects(name, seat) == []


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("dc", "match"),
    [
        ({"use_dc": False}, "use_dc: false"),
        ({"dc_method": "soft"}, "dc_method='soft'"),
        ({"dc_method": None}, "a 'no DC' dc_method"),
        ({"dc_method": "none"}, "a 'no DC' dc_method"),
    ],
)
def test_the_seat_requires_the_generator_hard_dc(name: str, dc: dict, match: str) -> None:
    seat = {"force_pure_kspace": False, "condition_with_smaps": False, "kspace_geometry_planes": []}
    defects = unrolled_seat_defects(name, {**seat, **dc})
    assert len(defects) == 1 and match in defects[0]


@pytest.mark.parametrize("name", NAMES)
def test_declared_hard_dc_passes(name: str) -> None:
    seat = {"force_pure_kspace": False, "condition_with_smaps": False, "kspace_geometry_planes": []}
    assert unrolled_seat_defects(name, {**seat, "use_dc": True, "dc_method": "hard"}) == []

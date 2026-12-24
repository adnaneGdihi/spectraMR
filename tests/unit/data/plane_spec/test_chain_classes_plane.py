"""The plane classes of the chain walk (``chain_classes.PLANE``): every built transform is one,
an unknown name is refused, and no plane import happens before a walk asks for one."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import chain_from_steps, walk_chain
from spectramr.data.chain.noise_gate_plan import NoiseGatePlan
from spectramr.data.chain.registry import build_transform, get_transform
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.transforms.test_chain_stage_table import CONFIGS

_EXPERIMENTS = Path(__file__).resolve().parents[4] / "experiments"
_ARM = "active/experiment_11e_nafnet_fourier.yaml"


def _flat(transforms):
    for t in transforms:
        yield t
        members = getattr(t, "transforms", None)
        if isinstance(getattr(t, "transforms_dict", None), dict):
            members = list(t.transforms_dict)
        yield from _flat(members or ())


_AUGMENT_ALL = AugmentationConfigSchema(
    enabled=True,
    enable_flip=True,
    enable_rotation=True,
    enable_elastic_deformation=True,
    enable_gamma=True,
    enable_brightness=True,
    enable_contrast=True,
    enable_noise=True,
    enable_bias_field=True,
    enable_rician_noise=True,
    enable_motion_blur=True,
    enable_blur=True,
    enable_ghosting=True,
    enable_spike=True,
    enable_anisotropy=True,
    enable_b0_distortion=True,
)
_MORE: dict[str, dict[str, Any]] = {
    "augmented_resampled": {
        "augmentation_config": _AUGMENT_ALL,
        "resample_enabled": True,
        "resample_strategy": "isotropic",
        "resample_target_spacing": (1.0, 1.0, 1.0),
        "crop_or_pad_enabled": True,
        "crop_or_pad_target_shape": (32, 32, 1),
        "crop_or_pad_padding_mode": "zero",
        "dwi_metadata_enabled": True,
        "noise_gate": NoiseGatePlan(keys=("target",), sources=("data.target_contrast",)),
    },
    "truncated_svd": {
        "dataset_type": "kspace",
        "coil_processing_mode": "svd",
        "num_virtual_coils": 2,
        "kspace_truncation": (16, 16),
        "patch_size": (16, 16, 1),
    },
}
_ALL: dict[str, dict[str, Any]] = {**CONFIGS, **_MORE}


@pytest.mark.parametrize("role", ["train", "val"])
@pytest.mark.parametrize("name", sorted(_ALL))
def test_every_transform_the_walk_builds_is_a_plane_class(name, role):
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane as plane

    steps = list(walk_chain(TransformChainConfig(**_ALL[name]), role))
    built = list(_flat(t for step in steps for t in step.transforms))
    assert built
    stray = [type(t).__qualname__ for t in built if not isinstance(t, plane.Transform)]
    assert not stray, f"not built from PLANE: {stray}"


def test_a_registered_transform_is_built_as_its_plane_class():
    pytest.importorskip("spectramr_io")
    built = build_transform("coil_subset", keep=(0, 1))
    assert type(built) is PLANE.twin("CoilSubset") is get_transform("coil_subset").cls


@pytest.mark.parametrize("role", ["train", "val"])
def test_the_plane_walk_of_a_fastmri_arm_builds_only_plane_classes(role):
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane as plane
    from spectramr.config.settings import TrainingSettings
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings

    settings = TrainingSettings.from_yaml(_EXPERIMENTS / _ARM)
    patch = tuple(settings.data.sampling.patch_size)
    config = chain_config_from_settings(settings, patch_size=patch)
    steps = list(walk_chain(config, role))
    built = list(_flat(t for step in steps for t in step.transforms))
    assert all(isinstance(t, plane.Transform) for t in built)
    assert isinstance(chain_from_steps(steps), plane.project.TracedCompose)


def test_a_name_with_no_plane_class_is_refused(monkeypatch):
    pytest.importorskip("spectramr_io")
    import importlib

    from spectramr.data.plane_spec.chain_classes import _PLANE_MODULES

    class _PlantedUnported:
        pass

    with pytest.raises(PlaneRefused) as err:
        PLANE.twin(_PlantedUnported.__name__)
    assert (err.value.area, err.value.kind) == ("stage", "_PlantedUnported")
    # Every stage in the table now has a twin, so the walk is planted with one taken away.
    for module in _PLANE_MODULES:
        monkeypatch.delattr(importlib.import_module(module), "GraphEncodingTransform", raising=False)
    graph = TransformChainConfig(**CONFIGS["multi_echo_graph"])
    with pytest.raises(PlaneRefused) as err:
        list(walk_chain(graph, "train"))
    assert (err.value.area, err.value.kind) == ("stage", "GraphEncodingTransform")


def _run(code: str, *, block_native: bool) -> subprocess.CompletedProcess:
    root = Path(__file__).resolve().parents[4]
    prelude = "import sys\n" + ("sys.modules['spectramr_io'] = None\n" if block_native else "")
    env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    env.pop("SPECTRAMR_DATA_BACKEND", None)
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", prelude + code], cwd=root, env=env, capture_output=True, text=True
    )


def _probe(code: str, *, block_native: bool) -> str:
    out = _run(code, block_native=block_native)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


_PLANE_WALK = """
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
build_transform_chain(TransformChainConfig(), "train")
print("built")
"""
_PLANE_LOADED = """
import spectramr.data.plane_spec.chain_classes
print("spectramr.data.plane" in sys.modules)
"""


def test_a_walk_raises_the_required_dependency_error_without_the_extension():
    # spectramr-io is a required dependency (core/native_extension.py): no walk degrades without it.
    assert _probe(_PLANE_WALK, block_native=False) == "built"
    out = _run(_PLANE_WALK, block_native=True)
    assert out.returncode != 0
    assert "ImportError: spectramr-io is a required dependency" in out.stderr


def test_importing_the_chain_classes_does_not_import_the_plane():
    pytest.importorskip("spectramr_io")
    assert _probe(_PLANE_LOADED, block_native=False) == "False"


def test_the_plane_import_probe_reports_a_planted_import():
    # The detector must see a planted import, or the clean assertion above proves nothing.
    pytest.importorskip("spectramr_io")
    assert _probe("import spectramr.data.plane\n" + _PLANE_LOADED, block_native=False) == "True"


_PLANNER_LOADED = """
import spectramr.data.chain.chain_plan, spectramr.data.chain.chain_config_reader
print(sorted(m for m in ("torchio",) if m in sys.modules))
"""


def test_the_planner_imports_no_torchio():
    assert _probe(_PLANNER_LOADED, block_native=False) == "[]"


def test_the_planner_import_probe_reports_a_planted_import():
    planted = "import sys\nsys.modules['torchio'] = sys\n" + _PLANNER_LOADED
    assert _probe(planted, block_native=False) == "['torchio']"

"""SIMULATED training bodies of the 3-D lesion prior."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("spectramr_io.lesion_carry", reason="needs a spectramr_io with lesion_carry")

_PATH = Path(__file__).parents[3] / "scripts" / "data" / "scanner_twin" / "lesion_synthetic.py"
_SPEC = importlib.util.spec_from_file_location("lesion_synthetic", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
synthetic = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(synthetic)


def test_the_bodies_are_nested_compartments_in_their_own_anatomy():
    masks, anatomy, people = synthetic.synthetic_bodies(
        "prostate", "analytic", 2, 0, torch.device("cpu")
    )
    g = synthetic.GRID_3D
    assert masks.shape == (2, 3, g, g, g) and anatomy.shape == (2, 1, g, g, g)
    whole, rim, core = masks.unbind(1)
    assert whole.any() and bool((core <= rim).all()) and bool((rim <= whole).all())
    assert len(set(people)) == 2 and all(p.startswith("prostate/") for p in people)
    with pytest.raises(ValueError, match="synthetic lesions"):
        synthetic.synthetic_bodies("knee", "analytic", 1, 0, torch.device("cpu"))

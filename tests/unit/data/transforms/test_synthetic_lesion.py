"""Tests for ``SyntheticLesionTransform`` validation paths.

Targets ``spectramr.data.plane.project.synthetic_lesion``. The full transform
exercises ``MultiPhysicsBlochLayer`` over volumetric tissue parameters
— that's covered in the integration tier. Here we restrict scope to
the validation surface (preset names, custom-dict completeness, range
checks) and the Gaussian-blob helper.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.data.plane_spec.synthetic_lesion_params import (
    _LESION_PRESETS,
    _TISSUE_TABLE_3T,
    _gaussian_blob_3d,
)
from spectramr.data.plane.project.synthetic_lesion import SyntheticLesionTransform


# ---------------------------------------------------------------------------
# Preset table & tissue table
# ---------------------------------------------------------------------------


def test_lesion_presets_have_required_keys() -> None:
    """Every preset has ``d_rho``, ``d_t1``, ``d_t2`` shifts."""
    for name, preset in _LESION_PRESETS.items():
        assert {"d_rho", "d_t1", "d_t2"} <= preset.keys(), (
            f"preset {name!r} missing required keys"
        )


def test_tissue_table_has_canonical_classes() -> None:
    """``_TISSUE_TABLE_3T`` covers WM, GM, CSF and background."""
    assert {"wm", "gm", "csf", "background"} <= _TISSUE_TABLE_3T.keys()
    for cls, params in _TISSUE_TABLE_3T.items():
        assert {"rho", "t1", "t2"} <= params.keys()


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


def test_construction_unknown_preset_raises() -> None:
    """Unknown lesion preset → ``ValueError`` listing valid presets."""
    with pytest.raises(ValueError, match="lesion_type must be one of"):
        SyntheticLesionTransform(lesion_type="not_a_real_lesion")


def test_construction_custom_dict_missing_keys_raises() -> None:
    """Custom dict missing any of ``d_rho|d_t1|d_t2`` → ``ValueError``."""
    with pytest.raises(ValueError, match="custom lesion_type must contain"):
        SyntheticLesionTransform(lesion_type={"d_rho": 0.1})  # missing d_t1, d_t2




def test_construction_zero_n_lesions_raises() -> None:
    """``n_lesions < 1`` → ``ValueError``."""
    with pytest.raises(ValueError, match="n_lesions must be >= 1"):
        SyntheticLesionTransform(n_lesions=0)


def test_construction_negative_radius_raises() -> None:
    """Non-positive radius → ``ValueError``."""
    with pytest.raises(ValueError, match="radius_voxels must be positive"):
        SyntheticLesionTransform(radius_voxels=(0.0, 5.0))


def test_construction_negative_jitter_raises() -> None:
    """Negative jitter → ``ValueError``."""
    with pytest.raises(ValueError, match="intensity_jitter must be >= 0"):
        SyntheticLesionTransform(intensity_jitter=-0.1)




# ---------------------------------------------------------------------------
# Bloch sub-network is frozen
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Gaussian blob helper
# ---------------------------------------------------------------------------


def test_gaussian_blob_peak_at_centre() -> None:
    """The blob attains its maximum at the centre voxel."""
    blob = _gaussian_blob_3d(
        shape=(16, 16, 16),
        centre=(8, 8, 8),
        radius=4.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert blob[8, 8, 8] == blob.max()


def test_gaussian_blob_decays_with_distance() -> None:
    """Voxels further from centre have lower amplitude."""
    blob = _gaussian_blob_3d(
        shape=(16, 16, 16),
        centre=(8, 8, 8),
        radius=4.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    near = blob[8, 9, 8]   # 1 voxel from centre
    far = blob[8, 14, 8]   # 6 voxels from centre
    assert near > far


def test_gaussian_blob_shape_matches_request() -> None:
    """Blob shape equals the requested ``(X, Y, Z)``."""
    blob = _gaussian_blob_3d(
        shape=(8, 16, 24),
        centre=(4, 8, 12),
        radius=3.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert blob.shape == (8, 16, 24)


def test_gaussian_blob_radius_zero_is_safe() -> None:
    """Zero radius is clamped to a small positive sigma → no NaN."""
    blob = _gaussian_blob_3d(
        shape=(4, 4, 4),
        centre=(2, 2, 2),
        radius=0.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert torch.isfinite(blob).all()


# ---------------------------------------------------------------------------
# Crude tissue lookup
# ---------------------------------------------------------------------------






def test_registered_name_builds_and_changes_the_image() -> None:
    """``data.processing.transforms: [{name: synthetic_lesion}]`` resolves and edits the image."""
    import spectramr.data.plane as tio
    from spectramr.data.chain.registry import build_transform, get_transform

    entry = get_transform("synthetic_lesion")
    from spectramr.data.plane import project as plane_project

    assert entry.cls is plane_project.SyntheticLesionTransform
    assert entry.randomness == "train_only"

    transform = build_transform("synthetic_lesion", n_lesions=1, keys=["input"], seed=0)
    image = torch.rand(1, 12, 12, 4) + 0.5
    subject = tio.Subject(input=tio.ScalarImage(tensor=image.clone()))
    out = transform(subject)
    assert out["input"].data.shape == image.shape
    assert not torch.equal(out["input"].data, image)


def _paired_subject():
    import spectramr.data.plane as tio

    base = torch.rand(1, 16, 16, 6) + 0.5
    return base, tio.Subject(
        input=tio.ScalarImage(tensor=base.clone()), target=tio.ScalarImage(tensor=base.clone())
    )




def test_lesions_differ_across_seeds() -> None:
    results = []
    for seed in (0, 1):
        torch.manual_seed(0)
        _, subject = _paired_subject()
        results.append(SyntheticLesionTransform(n_lesions=2, seed=seed)(subject)["input"].data)
    assert not torch.equal(results[0], results[1])

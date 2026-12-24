"""Which volumes a quality match reads, and how each one's geometry is measured."""

from __future__ import annotations

import json

import numpy as np
import pytest

from spectramr.infrastructure.physics.acquisition_params import (
    MissingAcquisitionParameter,
)
from spectramr.infrastructure.training.strategies.qm_selection import (
    acquisition_and_weighting,
    acquisition_of_path,
    hq_source_paths,
    pair_weighting,
    record_path,
    ref_spacing_mm,
    select_paths,
)
from tests.utils import nifti_fixture as nii
from tests.utils.manifest_v1 import build_ulf_manifest


def _nifti(path, zooms=(1.0, 1.0, 1.0)):
    nii.save(nii.Nifti1Image(np.zeros((4, 4, 2), np.float32), np.diag([*zooms, 1.0])), str(path))
    return str(path)


def _ulf(tmp_path, subjects, **kw):
    """A crate-built ULF manifest: 0.064 T inputs and 3 T ``acq-highres`` targets per subject."""
    return str(build_ulf_manifest(tmp_path, subjects, **kw))


def _names(paths):
    return [p.rsplit("/", 1)[-1] for p in paths]


def test_select_paths_filters_by_field_and_contrast(tmp_path):
    m = _ulf(tmp_path, ["01", "02"], contrasts=("T1w", "T2w"))
    got = select_paths(m, field_t=0.064, contrast="T1w_64mT")
    assert _names(got) == [
        "sub-01_ses-01_run-1_T1w.nii.gz",
        "sub-02_ses-01_run-1_T1w.nii.gz",
    ]
    assert all("64mT_data" in p for p in got)


def test_select_paths_raises_and_lists_fields_when_nothing_matches(tmp_path):
    m = _ulf(tmp_path, ["01"])
    with pytest.raises(ValueError, match="Fields present"):
        select_paths(m, field_t=0.1)


def test_unpaired_hq_side_is_the_declared_field_not_the_whole_manifest(tmp_path):
    # Planted: a mixed-field manifest must not hand 0.064 T volumes to the HQ side.
    m = _ulf(tmp_path, ["01"], contrasts=("T1w", "T2w"))
    got = hq_source_paths(
        pair_layout=None,
        field_pairs=None,
        hq_manifest=m,
        source_field_t=3.0,
        contrast="acq-highres_T1w_3T",
    )
    assert _names(got) == ["sub-01_acq-highres_T1w.nii.gz"]


def test_hq_side_of_an_explicit_restoration_pair_is_the_target(tmp_path):
    # The restoration naming inverts: the HQ source of a degradation is the TARGET.
    pairs = [("/hq/3t.nii.gz", "/lq/64mt.nii.gz")]
    got = hq_source_paths(
        pair_layout="explicit",
        field_pairs=pairs,
        hq_manifest=None,
        source_field_t=None,
        contrast=None,
    )
    assert got == ["/hq/3t.nii.gz"]


def test_field_keyed_pairs_take_the_source_side(tmp_path):
    pairs = [("/src/3t.nii.gz", "/dst/01t.nii.gz")]
    got = hq_source_paths(
        pair_layout="field_keyed",
        field_pairs=pairs,
        hq_manifest=None,
        source_field_t=None,
        contrast=None,
    )
    assert got == ["/src/3t.nii.gz"]


def test_no_manifest_and_no_pairs_is_undeclared_not_empty():
    assert (
        hq_source_paths(
            pair_layout=None,
            field_pairs=None,
            hq_manifest=None,
            source_field_t=None,
            contrast=None,
        )
        is None
    )


def test_nifti_spacing_comes_from_the_affine(tmp_path):
    from spectramr.data.reference_volume import load_reference_volume

    path = _nifti(tmp_path / "v.nii.gz", zooms=(0.5, 0.5, 2.5))
    assert ref_spacing_mm(path, load_reference_volume(path)) == pytest.approx((2.5, 0.5, 0.5))


def test_spacing_raises_when_a_volume_has_neither_affine_nor_header():
    with pytest.raises(ValueError, match="no voxel spacing"):
        ref_spacing_mm("/x.h5", {"data": None, "header": None, "spacing_mm": None})


def test_nifti_acquisition_is_read_from_the_sidecar(tmp_path):
    path = _nifti(tmp_path / "v.nii.gz")
    (tmp_path / "v.json").write_text(
        json.dumps({"MagneticFieldStrength": 0.064, "RepetitionTime": 1.2})
    )
    acq = acquisition_of_path(path)
    assert acq.field_strength_t == pytest.approx(0.064)
    assert acq.tr_ms == pytest.approx(1200.0)


def test_nifti_without_a_sidecar_raises_rather_than_defaulting(tmp_path):
    path = _nifti(tmp_path / "v.nii.gz")
    with pytest.raises(FileNotFoundError, match="acquisition_prior: false"):
        acquisition_of_path(path)


def test_nifti_sidecar_without_field_strength_raises(tmp_path):
    path = _nifti(tmp_path / "v.nii.gz")
    (tmp_path / "v.json").write_text(json.dumps({"RepetitionTime": 1.2}))
    with pytest.raises(MissingAcquisitionParameter):
        acquisition_of_path(path)


def test_split_pairs_is_seeded_disjoint_and_leaves_both_sides_nonempty():
    from spectramr.infrastructure.training.strategies.qm_selection import split_pairs

    pairs = [(f"/hq/{i}.nii.gz", f"/lq/{i}.nii.gz") for i in range(8)]
    fit_a, held_a = split_pairs(pairs, 0.25, seed=3)
    fit_b, held_b = split_pairs(pairs, 0.25, seed=3)
    assert (fit_a, held_a) == (fit_b, held_b)  # reproducible
    assert len(held_a) == 2 and len(fit_a) == 6
    assert not set(fit_a) & set(held_a)


def test_split_pairs_raises_when_one_side_would_be_empty():
    # Planted: a fraction that leaves nothing to score (or nothing to fit) must refuse.
    from spectramr.infrastructure.training.strategies.qm_selection import split_pairs

    pairs = [("/hq/a.nii.gz", "/lq/a.nii.gz"), ("/hq/b.nii.gz", "/lq/b.nii.gz")]
    with pytest.raises(ValueError, match="both must be at least one"):
        split_pairs(pairs, 0.1, seed=0)  # rounds to zero held out
    with pytest.raises(ValueError, match="both must be at least one"):
        split_pairs(pairs, 0.9, seed=0)  # rounds to every pair held out


def test_split_pairs_rejects_a_fraction_outside_the_open_interval():
    from spectramr.infrastructure.training.strategies.qm_selection import split_pairs

    with pytest.raises(ValueError, match="must lie in"):
        split_pairs([("/a", "/b")], 1.0, seed=0)


@pytest.mark.parametrize(
    ("contrast", "expected"),
    [
        ("acq-highres_T2w_3T", ("highres", "T2W")),
        ("T1w_acq-localizer_64mT", ("localizer", "T1W")),
        ("ADC_64mT", (None, "ADC")),
        ("acq-highres_adc_3T", ("highres", "ADC")),
    ],
)
def test_a_contrast_name_splits_into_its_acquisition_and_weighting(contrast, expected):
    assert acquisition_and_weighting(contrast) == expected


def test_each_side_pairs_only_on_its_declared_acquisition():
    assert pair_weighting({"contrast": "acq-highres_T1w_3T"}, high_field=True) == "T1W"
    assert pair_weighting({"contrast": "acq-lowres_T1w_3T"}, high_field=True) is None
    assert pair_weighting({"contrast": "T1w_64mT"}, high_field=False) == "T1W"
    assert pair_weighting({"contrast": "T1w_acq-localizer_64mT"}, high_field=False) is None
    assert pair_weighting({"contrast": "acq-highres_T1w_3T"}, high_field=False) is None


def test_a_record_path_is_its_absolute_key_and_never_the_root_free_fragment():
    assert record_path({"relative_path": "a/b.nii.gz", "primary_path": "/r/a/b.nii.gz"}) == "/r/a/b.nii.gz"
    assert record_path({"relative_path": "a/b.nii.gz"}) is None


def test_every_selector_reads_the_manifest_once(tmp_path, monkeypatch):
    import spectramr.data.index.manifest_v1 as v1
    from spectramr.infrastructure.training.strategies import quality_matching_strategy as qms

    m = _ulf(tmp_path, ["01", "02"])
    calls = []
    real = v1.read_v1
    monkeypatch.setattr(v1, "read_v1", lambda *a, **k: calls.append(a) or real(*a, **k))
    for select in (
        lambda: select_paths(m, field_t=0.064),
        lambda: qms.cohort_volume_paths(m),
        lambda: qms.select_field(m, 3.0),
        lambda: qms.select_field_pairs(m, 3.0, 0.064),
        lambda: qms.select_explicit_pairs(m),
    ):
        calls.clear()
        select()
        assert len(calls) == 1

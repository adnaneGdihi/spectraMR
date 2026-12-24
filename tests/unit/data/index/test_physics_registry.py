"""Characterization of ``data/index/physics_registry.py`` (paired-dataset physics vector)."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.index import physics_registry as pr
from spectramr.data.index.physics_registry import (
    PHYSICS_REGISTRY,
    get_physics_vector,
    normalize_physics,
)
from spectramr.infrastructure.physics.physics_registry import (
    PHYSICS_REGISTRY as INFRA_PHYSICS_REGISTRY,
)

#: (TR, TE, TI, B0, b_value, flip) per key, as the module declares them today.
_ROWS = {
    "64mT_T1w": (880.0, 5.03, 340.0, 0.064, 0.0, 90.0),
    "64mT_T2w": (2000.0, 194.8, 0.0, 0.064, 0.0, 90.0),
    "64mT_FLAIR": (3500.0, 175.1, 1290.0, 0.064, 0.0, 90.0),
    "64mT_DWI": (1000.0, 76.22, 100.0, 0.064, 900.0, 90.0),
    "3T_T1w": (10.0, 4.58, 0.0, 3.0, 0.0, 12.0),
    "3T_T2w": (4645.0, 80.0, 0.0, 3.0, 0.0, 90.0),
    "3T_FLAIR": (11000.0, 125.0, 2800.0, 3.0, 0.0, 90.0),
    "3T_DWI": (2827.0, 73.0, 0.0, 3.0, 1000.0, 90.0),
}


def test_normalisation_constants_are_pinned() -> None:
    assert (pr.MAX_TR, pr.MAX_TE, pr.MAX_TI, pr.MAX_B0) == (11000.0, 200.0, 3000.0, 3.0)
    assert (pr.MAX_B_VALUE, pr.MAX_FLIP) == (1000.0, 90.0)


def test_registry_rows_are_pinned() -> None:
    assert PHYSICS_REGISTRY == _ROWS


def test_normalize_physics_divides_each_field_by_its_max_and_does_not_clip() -> None:
    out = normalize_physics(22000.0, 400.0, 6000.0, 6.0, 2000.0, 180.0)
    assert out == (2.0, 2.0, 2.0, 2.0, 2.0, 2.0)


def test_normalize_physics_defaults_are_b_value_zero_and_flip_90() -> None:
    assert normalize_physics(0.0, 0.0, 0.0, 0.0) == (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize("key", sorted(_ROWS))
def test_vector_for_each_registry_key_is_the_normalised_row(key: str) -> None:
    field, contrast = key.split("_")
    vec = get_physics_vector(f"sub-01_acq-{field}_{contrast}.nii.gz")
    assert vec.dtype == torch.float32 and tuple(vec.shape) == (6,)
    assert vec.tolist() == pytest.approx(list(normalize_physics(*_ROWS[key])), rel=1e-6)


@pytest.mark.parametrize(
    ("filename", "key"),
    [
        ("x_low_field_T1w.nii", "64mT_T1w"),
        ("x_swoop_T2w.nii", "64mT_T2w"),
        ("x_LF_FLAIR.nii", "64mT_FLAIR"),
        ("x_high_field_T1w.nii", "3T_T1w"),
        ("x_philips_FLAIR.nii", "3T_FLAIR"),
        ("x_HF_diffusion.nii", "3T_DWI"),
        ("x_64mT_dwi.nii", "64mT_DWI"),
        ("x_3T_T2_.nii", "3T_T2w"),
        ("x_3T_T1_.nii", "3T_T1w"),
    ],
)
def test_filename_tokens_select_the_registry_key(filename: str, key: str) -> None:
    expected = torch.tensor(normalize_physics(*_ROWS[key]), dtype=torch.float32)
    assert torch.equal(get_physics_vector(filename), expected)


def test_both_field_tokens_present_picks_64mt_first() -> None:
    both = get_physics_vector("64mT_to_3T_T1w.nii.gz")
    low = get_physics_vector("64mT_T1w.nii.gz")
    assert torch.equal(both, low)


def test_contrast_precedence_is_t1_then_t2_then_flair_then_dwi() -> None:
    t1 = get_physics_vector("3T_T1w_T2w_FLAIR_DWI.nii")
    assert torch.equal(t1, get_physics_vector("3T_T1w.nii"))
    t2 = get_physics_vector("3T_T2w_FLAIR_DWI.nii")
    assert torch.equal(t2, get_physics_vector("3T_T2w.nii"))
    flair = get_physics_vector("3T_FLAIR_DWI.nii")
    assert torch.equal(flair, get_physics_vector("3T_FLAIR.nii"))


def test_substring_match_means_unrelated_tokens_select_a_field() -> None:
    # "LF" and "HF" are matched as bare substrings, so any name containing them selects a field.
    assert torch.equal(get_physics_vector("SELF_T1w.nii"), get_physics_vector("64mT_T1w.nii"))
    assert torch.equal(get_physics_vector("CHF_T1w.nii"), get_physics_vector("3T_T1w.nii"))


@pytest.mark.parametrize(
    "filename",
    ["unknown_file.nii.gz", "64mT_PD.nii", "3T_.nii", "T1w_only.nii", "", "3t_t1w.nii"],
)
def test_no_field_or_no_contrast_gives_zeros_not_a_raise(filename: str) -> None:
    out = get_physics_vector(filename)
    assert out.dtype == torch.float32
    assert torch.equal(out, torch.zeros(6))


def test_p4_two_registries_named_physics_registry_disagree() -> None:
    """The data-index and infrastructure tables give 3T T1w different values."""
    data_tr, data_te, _, data_b0, _, _ = PHYSICS_REGISTRY["3T_T1w"]
    infra = INFRA_PHYSICS_REGISTRY["T1w"]
    assert (data_tr, data_te, data_b0) == (10.0, 4.58, 3.0)
    assert (infra.TR, infra.TE, infra.B0) == (8.0, 4.0, 3.0)
    assert set(PHYSICS_REGISTRY).isdisjoint(INFRA_PHYSICS_REGISTRY)


def test_p4_normalisation_denominators_differ_between_the_two_registries() -> None:
    infra_vec = INFRA_PHYSICS_REGISTRY["T1w"].to_normalized_tensor()
    # infrastructure: TR/10000, TE/200, TI/3000, B0/7.0 (four fields)
    assert tuple(infra_vec.shape) == (4,)
    assert infra_vec.tolist() == pytest.approx([8.0 / 10000.0, 4.0 / 200.0, 0.0, 3.0 / 7.0])
    # data index: TR/11000, B0/3.0 (six fields); the same scanner state is a different vector.
    assert get_physics_vector("3T_T1w.nii").tolist()[3] == pytest.approx(1.0)

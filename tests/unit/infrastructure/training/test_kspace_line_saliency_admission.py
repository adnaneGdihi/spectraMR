"""The ordered admission table of the k-space line saliency diagnostic, one row per reason."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.training.kspace_line_saliency_admission import (
    REASONS,
    kspace_line_saliency_admissibility,
    kspace_line_saliency_batch_admissibility,
)

_OK = {
    "world_size": 1,
    "sanity_check": False,
    "test_set_declared": True,
    "test_pass_infer": False,
    "validate_only": False,
    "forward_kind": "single",
    "sampler_line_seam": False,
    "ensemble": True,
    "full_coil_reference": True,
    "cascade_rung_on_ladder": False,
    "loader_serves_kspace": True,
    "phase_encode_axis": -1,
    "mask_line_dim": -1,
    "multislice": False,
    "adapters": False,
    "recorrupted_inference": False,
    "coil_manifold_projection": False,
    "compile_": False,
}

#: A sampler arm with its seam wired and nothing the scoring frame does not model.
_SAMPLER = {
    "forward_kind": "sampler",
    "sampler_line_seam": True,
    "ensemble": False,
    "full_coil_reference": False,
    "cascade_rung_on_ladder": True,
}

_ROWS = [
    ({"world_size": 0}, "world_size"),
    ({"sanity_check": True}, "sanity_check"),
    ({"test_set_declared": False}, "no_test_set"),
    ({"test_pass_infer": True}, "test_pass_infer"),
    ({"world_size": 2}, "multi_rank"),
    ({"forward_kind": "bogus"}, "forward_unknown"),
    ({"forward_kind": "undeclared"}, "strategy_undeclared"),
    ({"forward_kind": "sampler"}, "sampler_seam_absent"),
    ({**_SAMPLER, "ensemble": True}, "ensemble"),
    ({**_SAMPLER, "full_coil_reference": True}, "full_coil_reference"),
    ({**_SAMPLER, "cascade_rung_on_ladder": False}, "cascade_rung_off_ladder"),
    ({**_SAMPLER, "loader_serves_kspace": False}, "input_not_kspace"),
    ({"loader_serves_kspace": False}, "input_not_kspace"),
    ({"phase_encode_axis": None}, "axis_undeclared"),
    ({"phase_encode_axis": 0}, "axis_invalid"),
    ({"mask_line_dim": None}, "mask_direction_undeclared"),
    ({"mask_line_dim": -2}, "mask_not_on_pe_axis"),
    ({"multislice": True}, "multislice"),
    ({"adapters": True}, "adapters"),
    ({"recorrupted_inference": True}, "recorrupted_inference"),
    ({"coil_manifold_projection": True}, "coil_manifold_projection"),
    ({"compile_": True}, "compile"),
]


def test_the_clean_shape_is_admitted_on_either_axis() -> None:
    assert kspace_line_saliency_admissibility(**_OK).admitted
    # The four sampler flags are read only under a sampler (here all set to refuse).
    assert kspace_line_saliency_admissibility(**{**_OK, **_SAMPLER}).admitted
    other = {**_OK, "phase_encode_axis": -2, "mask_line_dim": -2}
    assert kspace_line_saliency_admissibility(**other).admitted


@pytest.mark.parametrize(("change", "key"), _ROWS, ids=[k for _, k in _ROWS])
def test_each_refusal_names_its_own_reason(change: dict, key: str) -> None:
    verdict = kspace_line_saliency_admissibility(**{**_OK, **change})
    assert not verdict.admitted and verdict.key == key
    assert verdict.reason == REASONS[key]


def test_an_earlier_row_wins_over_a_later_one() -> None:
    verdict = kspace_line_saliency_admissibility(
        **{**_OK, "forward_kind": "sampler", "compile_": True, "world_size": 2}
    )
    assert verdict.key == "multi_rank"


def test_a_validate_only_run_scores_an_infer_test_pass() -> None:
    assert kspace_line_saliency_admissibility(
        **{**_OK, "test_pass_infer": True, "validate_only": True}
    ).admitted


_BATCH = [
    ((False, False, False, False, False, False, False), "mask_absent", False),
    ((True, False, False, False, False, False, False), "full_kspace_absent", False),
    ((True, True, False, False, False, False, False), "layout_mismatch", False),
    ((True, True, True, False, False, False, False), "not_a_line_mask", False),
    ((True, True, True, True, False, False, False), "rung_unusable", False),
    ((True, True, True, True, True, False, False), "nondeterministic", False),
    ((True, True, True, True, True, True, False), "addone_reference_mismatch", True),
    ((True, True, True, True, True, True, True), None, True),
]


def test_every_reason_is_reachable_and_keyed() -> None:
    assert set(REASONS) == {k for _, k in _ROWS} | {k for _, k, _ in _BATCH if k}


@pytest.mark.parametrize(("flags", "key", "admitted"), _BATCH, ids=[str(k) for _, k, _ in _BATCH])
def test_the_batch_table_is_ordered(
    flags: tuple[bool, ...], key: str | None, admitted: bool
) -> None:
    names = (
        "mask_present",
        "full_kspace_present",
        "layouts_match",
        "line_mask",
        "rung_usable",
        "deterministic",
        "reference_matches",
    )
    verdict = kspace_line_saliency_batch_admissibility(**dict(zip(names, flags, strict=True)))
    # admitted with a key is the one partial admission: drop-one only.
    assert (verdict.key, verdict.admitted) == (key, admitted)

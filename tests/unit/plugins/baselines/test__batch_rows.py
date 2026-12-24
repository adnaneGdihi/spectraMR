"""A validation row is named by its slice, so its seed does not move with the batch size."""

from __future__ import annotations

import pytest
import torch
from spectramr_baselines._batch_rows import (
    require_slice_keys,
    row_contrasts,
    row_identities,
    slice_seed,
)


def test_a_slice_keeps_its_identity_and_seed_in_a_batch_of_one_and_of_two() -> None:
    alone = row_identities({"file_id": ["b"]}, 3, batch_index=7)
    pair = row_identities({"file_id": ["a", "b"]}, 6, batch_index=0)
    assert pair[3:] == alone == ["b:0", "b:1", "b:2"]
    assert [slice_seed(42, 8, k) for k in alone] == [slice_seed(42, 8, k) for k in pair[3:]]
    seeds = {slice_seed(42, level, k) for level in (2, 8, 32) for k in pair}
    assert len(seeds) == 18, "different slices or levels share a seed"


def test_the_slice_route_offsets_by_the_published_slice_index() -> None:
    batch = {"file_id": ["a", "b"], "slice_index": torch.tensor([5, 9])}
    assert row_identities(batch, 2, None) == ["a:5", "b:9"]


def test_without_a_file_id_the_global_row_index_is_used() -> None:
    assert row_identities({}, 2, batch_index=3) == ["#6", "#7"]
    with pytest.raises(ValueError, match="no stable identity"):
        row_identities({}, 2, batch_index=None)


def test_counts_that_do_not_divide_raise() -> None:
    with pytest.raises(ValueError, match="cannot label 3 rows"):
        row_identities({"file_id": ["a", "b"]}, 3, None)


def test_contrasts_expand_subject_major() -> None:
    assert row_contrasts({"contrast": ["T1", "FLAIR"]}, 4) == ["T1", "T1", "FLAIR", "FLAIR"]
    assert row_contrasts({}, 4) is None


def test_missing_slice_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="one slice key per row"):
        require_slice_keys(None, 2, "X")
    with pytest.raises(ValueError, match="got 1"):
        require_slice_keys(["a"], 2, "X")

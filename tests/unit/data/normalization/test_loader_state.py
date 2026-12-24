"""``data/normalization/loader_state.py``: the evidence a batch carries about normalization."""

from __future__ import annotations

import torch

from spectramr.data.normalization.loader_state import (
    UNNORMALIZED_EVIDENCE,
    LoaderNormalization,
    loader_normalization,
)

L = LoaderNormalization


def test_an_explicit_marker_wins():
    assert (
        loader_normalization({"kspace_normalized": torch.tensor([True, True])}, None) is L.APPLIED
    )
    assert loader_normalization({"kspace_normalized": [True, False]}, 2.0) is L.MARKED_RAW


def test_the_scale_is_evidence_only_when_it_is_not_identity():
    assert loader_normalization({}, None) is L.NO_EVIDENCE
    assert loader_normalization({}, torch.ones(2)) is L.IDENTITY_SCALE
    assert loader_normalization({}, torch.tensor([3.0])) is L.APPLIED


def test_every_unnormalized_verdict_has_evidence():
    assert set(UNNORMALIZED_EVIDENCE) == set(L) - {L.APPLIED}

"""SPEC-LIFECYCLE-001 I9: the card is built from the manifest and nothing else."""

import pytest

from spectramr.application.release_model_card import (
    DefaultedManifestError,
    model_card_from_manifest,
)
from spectramr.models.model_cards import ModelCard

_MANIFEST = {
    "run": {
        "config_fingerprint": "f",
        "git_sha": "a" * 40,
        "seed": 1,
        "run_id": "r1",
        "library_versions": {"spectramr": "9.9", "torch": "2.0"},
    },
    "data": {"split_hashes": {"train": "h"}, "complex_convention": "complex64"},
}


def test_the_error_is_a_value_error() -> None:
    assert issubclass(DefaultedManifestError, ValueError)


def test_the_card_is_a_model_card_built_from_manifest_fields() -> None:
    card = model_card_from_manifest(_MANIFEST)
    assert isinstance(card, ModelCard)
    assert "r1" in str(card.to_dict())


def test_a_manifest_with_a_defaulted_field_is_refused() -> None:
    bad = {**_MANIFEST, "data": {**_MANIFEST["data"], "prior_hash": "defaulted"}}
    with pytest.raises(DefaultedManifestError):
        model_card_from_manifest(bad)


def test_absent_sections_and_ops_are_declared_none_never_guessed() -> None:
    text = model_card_from_manifest(_MANIFEST).generate_markdown_report()
    for name in ("lifecycle", "calibration", "export", "ops"):
        assert f"## Provenance: {name}\n- **status**: declared-none" in text
    assert "- **complex_convention**: complex64" in text
    assert "MIT" not in text


def test_the_card_is_deterministic_and_carries_ops() -> None:
    ops = {"swa": {"n": 3}}
    first = model_card_from_manifest(_MANIFEST, ops).generate_markdown_report()
    assert first == model_card_from_manifest(_MANIFEST, ops).generate_markdown_report()
    assert "## Provenance: ops\n- **swa**: {'n': 3}" in first

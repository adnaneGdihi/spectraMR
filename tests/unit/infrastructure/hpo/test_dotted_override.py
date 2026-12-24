"""A legacy RENAMES spelling in an HPO/ablation dotted path lands on the canonical key."""

from __future__ import annotations

from spectramr.infrastructure.hpo.dotted_override import (
    apply_dotted_override,
    canonicalise_path_in,
)


def test_legacy_path_lands_on_canonical_key() -> None:
    cfg: dict = {}
    apply_dotted_override(cfg, "optimization.learning_rate", 1e-4)
    assert cfg == {"optimization": {"optimizer": {"learning_rate": 1e-4}}}


def test_legacy_leaf_in_base_is_folded_not_duplicated() -> None:
    cfg = {"optimization": {"learning_rate": 1e-3, "weight_decay": 1e-4}}
    apply_dotted_override(cfg, "optimization.learning_rate", 5e-5)
    assert cfg["optimization"] == {"weight_decay": 1e-4, "optimizer": {"learning_rate": 5e-5}}


def test_canonicalise_moves_legacy_value_when_canonical_absent() -> None:
    cfg = {"data": {"batch_size": 4}}
    assert canonicalise_path_in(cfg, "data.batch_size") == "data.loader.batch_size"
    assert cfg == {"data": {"loader": {"batch_size": 4}}}


def test_canonical_and_selector_paths_pass_through() -> None:
    cfg = {"losses": {"kspace": [{"name": "a", "weight": 1.0}]}}
    apply_dotted_override(cfg, "losses.kspace[name=a].weight", 0.5)
    assert cfg["losses"]["kspace"][0]["weight"] == 0.5
    assert canonicalise_path_in(cfg, "data.loader.batch_size") == "data.loader.batch_size"


def test_disagreeing_legacy_and_canonical_spellings_are_refused() -> None:
    """PLANTED: the loader refuses two spellings that disagree; the axis applier must too."""
    import pytest

    cfg = {"data": {"batch_size": 2, "loader": {"batch_size": 4}}}
    with pytest.raises(ValueError, match="disagree"):
        canonicalise_path_in(cfg, "data.batch_size")


def test_agreeing_legacy_and_canonical_spellings_fold_to_one() -> None:
    cfg = {"data": {"batch_size": 4, "loader": {"batch_size": 4}}}
    assert canonicalise_path_in(cfg, "data.batch_size") == "data.loader.batch_size"
    assert cfg == {"data": {"loader": {"batch_size": 4}}}


def test_has_dotted_path_reads_without_creating() -> None:
    from spectramr.infrastructure.hpo.dotted_override import has_dotted_path

    cfg = {"losses": {"image_losses": [{"name": "kl", "weight": 1.0}]}, "data": {"loader": {}}}
    assert has_dotted_path(cfg, "losses.image_losses[name=kl].weight")
    assert not has_dotted_path(cfg, "losses.image_losses[name=vq].weight")
    assert not has_dotted_path(cfg, "ema.decay")
    assert cfg == {
        "losses": {"image_losses": [{"name": "kl", "weight": 1.0}]},
        "data": {"loader": {}},
    }

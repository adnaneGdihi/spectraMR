"""HPO/ablation dotted paths against ``RENAMES``: a retired spelling is never rewritten.

Every record raises, so a retired path is left for the loader (or the search-space check) to
refuse by name. The ``fold`` posture is still supported: those tests plant a fold record.
"""

from __future__ import annotations

import dataclasses

import pytest

from spectramr.config.schemas.renames import RENAMES
from spectramr.infrastructure.hpo.dotted_override import (
    apply_dotted_override,
    canonicalise_path_in,
)


@pytest.fixture
def folding(monkeypatch):
    """Put the two renames these tests use at posture ``fold``."""
    for legacy in ("data.batch_size", "optimization.learning_rate"):
        monkeypatch.setitem(
            RENAMES, legacy, dataclasses.replace(RENAMES[legacy], posture="fold")
        )


@pytest.mark.parametrize("legacy", ["data.batch_size", "optimization.learning_rate"])
def test_a_retired_spelling_is_not_rewritten_and_the_loader_refuses_it(legacy) -> None:
    from spectramr.config.settings import TrainingSettings
    from tests.unit.config.test_settings import _minimal_config

    cfg = _minimal_config()
    TrainingSettings.settings_from_dict(_minimal_config())  # loads without the override
    assert canonicalise_path_in(cfg, legacy) == legacy
    assert cfg == _minimal_config()
    apply_dotted_override(cfg, legacy, 2)
    block, leaf = legacy.split(".")
    assert cfg[block][leaf] == 2
    with pytest.raises(ValueError, match=RENAMES[legacy].canonical.replace(".", r"\.")):
        TrainingSettings.settings_from_dict(cfg)


@pytest.mark.usefixtures("folding")
def test_legacy_path_lands_on_canonical_key() -> None:
    cfg: dict = {}
    apply_dotted_override(cfg, "optimization.learning_rate", 1e-4)
    assert cfg == {"optimization": {"optimizer": {"learning_rate": 1e-4}}}


@pytest.mark.usefixtures("folding")
def test_legacy_leaf_in_base_is_folded_not_duplicated() -> None:
    cfg = {"optimization": {"learning_rate": 1e-3, "weight_decay": 1e-4}}
    apply_dotted_override(cfg, "optimization.learning_rate", 5e-5)
    assert cfg["optimization"] == {"weight_decay": 1e-4, "optimizer": {"learning_rate": 5e-5}}


@pytest.mark.usefixtures("folding")
def test_canonicalise_moves_legacy_value_when_canonical_absent() -> None:
    cfg = {"data": {"batch_size": 4}}
    assert canonicalise_path_in(cfg, "data.batch_size") == "data.loader.batch_size"
    assert cfg == {"data": {"loader": {"batch_size": 4}}}


def test_canonical_and_selector_paths_pass_through() -> None:
    cfg = {"losses": {"kspace": [{"name": "a", "weight": 1.0}]}}
    apply_dotted_override(cfg, "losses.kspace[name=a].weight", 0.5)
    assert cfg["losses"]["kspace"][0]["weight"] == 0.5
    assert canonicalise_path_in(cfg, "data.loader.batch_size") == "data.loader.batch_size"


@pytest.mark.usefixtures("folding")
def test_disagreeing_legacy_and_canonical_spellings_are_refused() -> None:
    """PLANTED: the loader refuses two spellings that disagree; the axis applier must too."""
    cfg = {"data": {"batch_size": 2, "loader": {"batch_size": 4}}}
    with pytest.raises(ValueError, match="disagree"):
        canonicalise_path_in(cfg, "data.batch_size")


@pytest.mark.usefixtures("folding")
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

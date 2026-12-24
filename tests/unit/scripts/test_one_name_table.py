"""The frozen retired-spelling table (``scripts/migrations/_one_name_table.py``).

The containment test is what keeps old runs rebuildable through one-name phase 5: a PR
that stops a resolver accepting a name must add that name's translation, or this fails.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_DIR = Path(__file__).resolve().parents[3] / "scripts" / "migrations"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(_DIR))
    spec = importlib.util.spec_from_file_location("_one_name_table", _DIR / "_one_name_table.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def frozen(mod):
    return mod.load_table()


@pytest.fixture(scope="module")
def live(mod):
    return mod.build_table()["surfaces"]


def test_every_translation_lands_on_an_accepted_name(frozen) -> None:
    for surface, spec in frozen["surfaces"].items():
        bad = {k: v for k, v in spec["translate"].items() if v not in spec["accepted"]}
        assert not bad, f"{surface}: translations onto unaccepted names {bad}"
        assert not set(spec["held"]) & set(spec["translate"]), f"{surface}: held and translated"


def test_retired_names_are_translated(mod, frozen, live) -> None:
    """A name the snapshot accepted and the live resolver no longer does needs a translation."""
    from spectramr.config.strategy_former_names import OPERATION_REPLACED_STRATEGY_NAMES

    # A strategy replaced by a checkpoint operation has no strategy to translate to; its
    # own table names the operation, so a run record keeps the name and is refused with it.
    to_operation = set(OPERATION_REPLACED_STRATEGY_NAMES)
    assert to_operation == {"phys_residual_conformal", "equivariance_conformal"}
    for surface, spec in frozen["surfaces"].items():  # a half-populated registry reads green
        targets = set(spec["translate"].values()) - (to_operation if surface == "strategy" else set())
        assert targets and targets <= set(live[surface]["accepted"]), (
            f"{surface}: canonical targets missing live: {sorted(targets - set(live[surface]['accepted']))}"
        )
    assert len(live["model"]["accepted"]) > 269, "MODEL_REGISTRY populated only partially"
    lost = mod.stranded(frozen["surfaces"], live)
    if lost.get("strategy"):
        lost["strategy"] -= to_operation
        lost = {k: v for k, v in lost.items() if v}
    assert not lost, (
        f"no longer accepted and untranslated: {lost}; add them to "
        "one_name_translation.json in the PR that retires them"
    )


@pytest.mark.parametrize(
    "shape",
    ["alias_deleted", "canonical_deleted", "surface_deleted", "held_deleted"],
)
def test_planted_retirement_without_translation_is_caught(mod, shape: str) -> None:
    frozen = {
        "loss": {
            "fold": "lower",
            "accepted": {"mse", "l1", "mse_loss"},
            "translate": {"mse_loss": "mse"},
            "held": {"odd": "reason"},
        }
    }
    frozen["loss"]["accepted"].add("odd")
    live = {"loss": {"accepted": {"mse", "l1", "mse_loss", "odd"}}}
    assert mod.stranded(frozen, live) == {}
    if shape == "alias_deleted":  # a translated alias may go: nothing is stranded
        live["loss"]["accepted"] = {"mse", "l1", "odd"}
        assert mod.stranded(frozen, live) == {}
        return
    if shape == "canonical_deleted":
        live["loss"]["accepted"] = {"mse", "mse_loss", "odd"}
        assert mod.stranded(frozen, live) == {"loss": {"l1"}}
    elif shape == "held_deleted":  # held has no translation: deleting it strands its records
        live["loss"]["accepted"] = {"mse", "l1", "mse_loss"}
        assert mod.stranded(frozen, live) == {"loss": {"odd"}}
    else:
        assert mod.stranded(frozen, {}) == {"loss": {"mse", "l1", "odd"}}


def test_live_pairs_agree_with_the_snapshot(frozen, live) -> None:
    """A live alias the snapshot also translates must still land on the same name."""
    for surface, spec in frozen["surfaces"].items():
        moved = {
            k: (spec["translate"][k], v)
            for k, v in live[surface]["translate"].items()
            if k in spec["translate"] and spec["translate"][k] != v
        }
        assert not moved, f"{surface}: translations changed target {moved}"


def test_translate_folds_case_and_maps_aliases(mod) -> None:
    table = {
        "surfaces": {
            "loss": {
                "fold": "lower",
                "accepted": frozenset({"mse", "l1"}),
                "translate": {"mse_loss": "mse"},
                "held": {"odd": "reason"},
            }
        }
    }
    assert mod.translate(table, "loss", "mse") is None
    assert mod.translate(table, "loss", "MSE") == "mse"
    assert mod.translate(table, "loss", "MSE_Loss") == "mse"
    assert mod.translate(table, "loss", "odd") is None
    with pytest.raises(KeyError):
        mod.translate(table, "loss", "never_registered")


def test_held_spellings_are_never_translated(frozen) -> None:
    assert "cartesian_vd" in frozen["surfaces"]["sampling_pattern"]["held"]
    assert {"warmup_cosine", "warmup", "linear_warmup"} <= set(
        frozen["surfaces"]["scheduler"]["held"]
    )


def test_a_rebuild_never_drops_a_frozen_pair(mod) -> None:
    """Phase 5 deletes the live alias table; the committed pairs and fold must survive it."""
    frozen = {
        "surfaces": {
            "optimizer": {
                "fold": "strip_lower",
                "accepted": ["adamw", "adam_w"],
                "translate": {"adam_w": "adamw"},
                "held": {},
                "cleared": {},
            }
        }
    }
    live = {
        "surfaces": {
            "optimizer": {
                "fold": "exact",
                "accepted": ["adamw"],
                "translate": {},
                "held": {},
                "cleared": {},
            }
        }
    }
    merged = mod.merge_frozen(frozen, live)["surfaces"]["optimizer"]
    assert merged["translate"] == {"adam_w": "adamw"}
    assert merged["fold"] == "strip_lower"
    assert set(merged["accepted"]) == {"adamw", "adam_w"}

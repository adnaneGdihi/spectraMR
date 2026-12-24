"""Seed lookups: fixed-by-design constants, overrides, and the master-root guard."""

from __future__ import annotations

import pytest

from spectramr.core import seeding
from spectramr.core.seed_lookup import fixed_seed, fixed_seed_with_alias, stream_seed
from spectramr.core.seed_streams import STREAM_SPECS, Root, SeedStream
from spectramr.core.seeding import SeedPlan, derive_seed

pytestmark = pytest.mark.unit

_TODAYS_CONSTANTS = {
    "catalogue_diagonal": 1234,
    "catalogue_garbling": 2468,
    "catalogue_nuisance": 4321,
    "line_mask": 1234,
    "power_iteration": 0,
    "rademacher_probe": 0,
    "esd_probe": 0xC0FFEE,
    "quality_matching_fit": 0,
    "spectra_tta_split": 0,
    "marker": 0,
}


@pytest.fixture(autouse=True)
def _no_plan(monkeypatch) -> None:
    monkeypatch.setattr(seeding, "_ACTIVE", None)


@pytest.mark.parametrize(("name", "value"), sorted(_TODAYS_CONSTANTS.items()))
def test_the_default_reproduces_todays_constant(name: str, value: int) -> None:
    assert fixed_seed(name) == value
    assert SeedPlan(master=99, split=7).stream(name) == value


def test_every_fixed_stream_is_on_the_split_root_and_covered() -> None:
    fixed = {s.value for s, spec in STREAM_SPECS.items() if spec.verbatim}
    assert fixed == set(_TODAYS_CONSTANTS)
    assert all(STREAM_SPECS[SeedStream(n)].root is Root.SPLIT for n in fixed)


def test_an_override_replaces_the_constant_and_is_stamped(monkeypatch) -> None:
    plan = SeedPlan(master=1, overrides=(("catalogue_diagonal", 77),))
    monkeypatch.setattr(seeding, "_ACTIVE", plan)
    assert fixed_seed("catalogue_diagonal") == 77
    assert plan.provenance()["streams"]["catalogue_diagonal"]["root_seed"] == 77
    assert plan.provenance()["streams"]["catalogue_garbling"]["root_seed"] == 2468


def test_a_derived_stream_is_not_fixed() -> None:
    with pytest.raises(ValueError, match="not a fixed-by-design"):
        fixed_seed("mask")


def test_a_master_stream_needs_a_plan_and_a_split_stream_does_not(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="no plan"):
        stream_seed("sampler")
    assert stream_seed("ulf_corpus", "f") == derive_seed(42, "ulf_corpus", ("f",))
    assert stream_seed("validation_draw", "c", 0) == derive_seed(42, "validation_draw", ("c", 0))
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=3))
    assert stream_seed("sampler") == derive_seed(3, "sampler")


def test_the_alias_and_the_run_seed_must_not_both_be_set(monkeypatch) -> None:
    assert fixed_seed_with_alias("marker", None, "marker_seed") == 0
    assert fixed_seed_with_alias("marker", 5, "marker_seed") == 5
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan(master=1, overrides=(("marker", 2),)))
    assert fixed_seed_with_alias("marker", None, "marker_seed") == 2
    with pytest.raises(ValueError, match="both set"):
        fixed_seed_with_alias("marker", 5, "marker_seed")


@pytest.mark.parametrize(
    ("stream", "scope", "root", "golden"),
    [
        ("degradation_axis", ("rician",), 42, 4966999426073349616),
        ("esd_mix", (3,), 7, 8599411585179121610),
        ("ulf_corpus", ("abc",), 42, 6746192248870911477),
    ],
)
def test_goldens_of_the_b3_streams(stream, scope, root, golden) -> None:
    assert derive_seed(root, stream, scope) == golden


def test_goldens_of_the_b3_master_streams() -> None:
    plan = SeedPlan(master=42, data_rank=1)
    assert plan.stream("twin_degradation", 5) == 8709586319668239087
    assert plan.stream("motion_trajectory", 3) == 6971916395740318915
    assert plan.stream("noise") == 5307331018923559899
    assert plan.stream("sampler") == 355664469975839897

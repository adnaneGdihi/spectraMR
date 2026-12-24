"""What a split does with a group it cannot read matches the proven model.

The per-split ``substitute_unreadable_groups`` is read off the real
``DatasetInstantiator._create_m4raw_repetition`` (its dataset constructor spied on), and
its effect off the real ``M4RawRepetitionDataset.__getitem__`` on a corrupted group.
"""

from __future__ import annotations

import inspect
import json

import pytest
from bend_toolchain import BEND_ROOT, assert_covers, cases_program, plant
from test_bend_target_composition_serving import _dataset, _write_group

import spectramr.data.builders.dataset_instantiator as inst_mod
import spectramr.data.plane.datasets.m4raw as m4raw_mod
from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.plane_datasets import stub_dataset

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "declare" / "target_composition" / "model.bend"


_NEX_FIELDS = [
    "target_mode",
    "val_target_mode",
    "r2r_alpha",
    "r2r_covariance_source",
    "r2r_split_angle_deg",
    "r2r_whitening",
    "emit_alternate_input",
    "emit_heldout_repetitions",
    "n2n_pairing",
    "nex_target_exclude_input",
    "nex_fallback",
    "nex_registration",
    "input_repetition",
    "use_repetitions",
    "slice_level_records",
    "nex_shift_root",
    "nex_shifts_missing",
    "coil_maps_root",
    "coil_maps_missing",
    "coil_maps_recipe",
    "coil_maps_acs_size",
    "noise_fit_support_policy",
    "noise_covariance_root",
    "noise_covariance_missing",
]


def _split_flags(instantiator) -> dict[str, bool]:
    """``substitute_unreadable_groups`` as the instantiator passes it, per split."""
    calls: list[dict] = []
    spy = pytest.MonkeyPatch()
    stub_dataset(spy, "M4RawRepetitionDataset", lambda _h5, **kw: calls.append(kw) or [])
    spy.setattr(instantiator, "_seed_plan", SeedPlan(master=0), raising=False)
    fields = DataConfigSchema.model_fields
    cfg = DataConfigStub(
        kspace_percentile=0.99, normalize_kspace=True, single_contrast=True,
        log_scaling=False, validation_split=0, staging=fields["staging"].default_factory(),
        **{f: fields[f].default for f in _NEX_FIELDS},
    )  # fmt: skip
    try:
        instantiator._create_m4raw_repetition(
            cfg, [{"primary_path": "/x/a.h5"}], [{"primary_path": "/x/b.h5"}], None, None
        )
    finally:
        spy.undo()
    default = inspect.signature(m4raw_mod.M4RawRepetitionDataset).parameters
    default = default["substitute_unreadable_groups"].default
    train, val = (kw.get("substitute_unreadable_groups", default) for kw in calls)
    return {"Train": train, "Validation": val}


def _outcome(substitutes: bool, root) -> str:
    bad, _ = _write_group(root, "bad_T1", 3, seed=3)
    good, _ = _write_group(root, "good_T1", 3, seed=4)
    for f in bad:
        f.write_bytes(b"not an h5 file")
    ds = _dataset(bad + good, input_repetition="first", substitute_unreadable_groups=substitutes)
    idx = next(i for i in range(len(ds)) if "bad_T1" in str(ds.index[i]["paths"][0]))
    try:
        ds[idx]
    except RuntimeError:
        return "Raised"
    return "Substituted"


def _python_splits(instantiator, root) -> list[tuple[bool, str]]:
    flags = _split_flags(instantiator)
    out = []
    for split in ("Train", "Validation"):
        (root / split).mkdir()
        out.append((flags[split], _outcome(flags[split], root / split)))
    return out


@pytest.fixture(scope="module")
def bend_splits(bend_cases) -> list[tuple[bool, str]]:
    out = (
        "def moved(o: M.Outcome) -> Bool:\n  match o:\n    case M.Substituted{}:\n"
        "      True{}\n    case M.Raised{}:\n      False{}\n"
    )
    calls = [
        f"[M.substitutes(M.{s}{{}}), moved(M.on_unreadable(M.substitutes(M.{s}{{}})))]"
        for s in ("Train", "Validation")
    ]
    program = cases_program(calls, defs=out, returns="List<List<Bool>>")
    rows = bend_cases(
        "target_splits",
        program,
        model=MODEL,
        parse=lambda s: json.loads(s.replace("True{}", "true").replace("False{}", "false")),
    )
    return [(sub, "Substituted" if moved else "Raised") for sub, moved in rows]


def test_split_substitution_matches_the_proven_model(bend_splits, tmp_path) -> None:
    assert _python_splits(inst_mod.DatasetInstantiator, tmp_path) == bend_splits
    assert_covers({o for _, o in bend_splits}, {"Raised", "Substituted"}, "outcome")


def test_planted_validation_substitution_is_caught(bend_splits, monkeypatch, tmp_path) -> None:
    import spectramr.data.builders.dataset_routes as registry

    # The planted module re-registers its creators; let it, in a scratch registry.
    monkeypatch.setattr(registry, "DATASET_REGISTRY", {})
    old = "val_h5, transform=val_tfm, **val_kw)"
    mutant = plant(
        inst_mod,
        old,
        "val_h5, transform=val_tfm, substitute_unreadable_groups=True, **val_kw)",
        "DatasetInstantiator",
    )
    assert _python_splits(mutant, tmp_path) != bend_splits

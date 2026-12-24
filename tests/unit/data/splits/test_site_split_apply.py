"""H5/F8 at the load sites: role gating, route refusals, order and stamps (SPEC-LIFECYCLE-001)."""

import pytest

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema, FewShotConfigSchema
from spectramr.config.schemas.enums import SplitRole
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.splits.few_shot import FewShotError
from spectramr.data.splits.site_split import SiteSplitError
from spectramr.data.splits.site_split_apply import (
    SiteSplitSink,
    partition_pre_split,
    site_split_config,
)
from spectramr.data.splits.split_guard import records_digest
from tests.unit.data._site_records import site_cfg, write_manifest
from tests.utils.data_config_stub import DataConfigStub


def _rec(subject: str, site: str) -> dict:
    return {"primary_path": f"{subject}.h5", "subject_id": subject, "metadata": {"site": site}}


TRAIN = [_rec(f"a{i}", "hosp_a") for i in range(6)] + [_rec("c0", "Hosp_C")]
VAL = [_rec("b0", "hosp_b"), _rec("c1", "hosp_c")]


def _split(**kw) -> DataSplitConfigSchema:
    return DataSplitConfigSchema(**kw)


pytest.importorskip("spectramr_io")


def apply_site_split(split, train, val, sink):
    return partition_pre_split(split, train, val, sink, seed=0)


def test_without_either_knob_it_is_the_cap_alone_and_stamps_nothing() -> None:
    sink = SiteSplitSink()
    train, val = apply_site_split(_split(), list(TRAIN), list(VAL), sink)
    assert (train, val) == (TRAIN, VAL)
    assert (sink.sites, sink.few_shot, sink.test_records) == (None, None, [])


def test_test_sites_are_dropped_then_stamped_after_the_cap() -> None:
    sink = SiteSplitSink()
    split = _split(test_sites=["HOSP_C"], holdout_site="hosp_b", max_train_subjects=2)
    train, val = apply_site_split(split, list(TRAIN), list(VAL), sink)
    assert [r["subject_id"] for r in train] == ["a0", "a1"]
    assert [r["subject_id"] for r in val] == ["b0"]
    assert [r["subject_id"] for r in sink.test_records] == ["c0", "c1"]
    assert sink.sites == {
        "train": ["hosp_a"],
        "val": ["hosp_b"],
        "test": ["hosp_c"],
        "declared_test_sites": ["hosp_c"],
        "holdout_site": ["hosp_b"],
        "resolver": sink.sites["resolver"],
    }


def test_few_shot_draws_from_train_after_the_test_sites_are_dropped() -> None:
    sink = SiteSplitSink()
    split = _split(test_sites=["hosp_c"], few_shot={"num_subjects": 2, "seed": 4})
    train, val = apply_site_split(split, list(TRAIN), list(VAL), sink)
    pool = TRAIN[:6]
    selected = sink.few_shot["selected"]
    assert len(selected) == 2 and set(selected) <= {r["subject_id"] for r in pool}
    assert train == [r for r in pool if r["subject_id"] in selected]
    assert val == [VAL[0]]
    # The pool digest is of the table the one capping and drawing call read: both sides.
    assert sink.few_shot == {
        "num_subjects": 2,
        "seed": 4,
        "seed_origin": "explicit",
        "pool_sha256": records_digest([*pool, VAL[0]]),
        "selected": selected,
    }


def test_an_unset_few_shot_seed_draws_with_the_sinks_derived_seed() -> None:
    derived = SiteSplitSink(derived_few_shot_seed=7)
    split = _split(test_sites=["hosp_c"], few_shot={"num_subjects": 2})
    apply_site_split(split, list(TRAIN), list(VAL), derived)
    explicit = SiteSplitSink()
    apply_site_split(
        _split(test_sites=["hosp_c"], few_shot={"num_subjects": 2, "seed": 7}),
        list(TRAIN),
        list(VAL),
        explicit,
    )
    assert (derived.few_shot["seed"], derived.few_shot["seed_origin"]) == (7, "derived")
    assert derived.few_shot["selected"] == explicit.few_shot["selected"]


def test_an_explicit_few_shot_seed_ignores_the_derived_one() -> None:
    sink = SiteSplitSink(derived_few_shot_seed=7)
    split = _split(few_shot={"num_subjects": 2, "seed": 4})
    apply_site_split(split, list(TRAIN[:6]), list(VAL), sink)
    assert (sink.few_shot["seed"], sink.few_shot["seed_origin"]) == (4, "explicit")


def test_an_unset_few_shot_seed_without_a_sink_raises() -> None:
    split = _split(few_shot={"num_subjects": 2})
    with pytest.raises(FewShotError, match="unset"):
        apply_site_split(split, list(TRAIN[:6]), list(VAL), None)


def test_a_travelling_subject_is_refused_by_the_crate() -> None:
    """Behaviour change: Python kept a0's train scans and fed a0 to the split guard as test; the
    crate refuses a subject on both sides of the test-site boundary."""
    moved = [_rec("a0", "hosp_c")]
    with pytest.raises(ValueError, match="patient-level leakage"):
        apply_site_split(_split(test_sites=["hosp_c"]), list(TRAIN[:6]), moved, SiteSplitSink())


# --- the characterisation: the retired Python owners and the crate agree --------------------
# partition_by_site / drop_test_sites / _first_subjects were compared with the crate on this pool
# (13 cases, identical); the expected sides below are what both produced.

SITES = ["Hosp_A", "hosp_b", "HOSP_C", "hosp_d"]
POOL = [
    {"path": f"{s[-1].lower()}{i}_{k}.h5", "subject_id": f"{s[-1].lower()}{i}", "site": s}
    for k in range(2)
    for i in range(3)
    for s in SITES
]


def _pool_split(tmp_path, split, sink, rows=POOL):
    """The manifest pool route (``ManifestLoader.load_index``) over ``rows`` written as manifest v1."""
    data = site_cfg(None, manifest=write_manifest(tmp_path, rows))
    data.split = split
    out = ManifestLoader.load_index(data, 0, sink)
    return out.train, out.val


def _ids(rs):
    return sorted({r["subject_id"] for r in rs})


@pytest.mark.parametrize(
    ("kw", "train", "val", "test"),
    [
        ({"holdout_site": "HOSP_B "}, "acd", "b", ""),
        ({"holdout_site": ["hosp_b", "hosp_c"]}, "ad", "bc", ""),
        ({"holdout_site": "hosp_b", "train_sites": ["hosp_a", "hosp_d"]}, "ad", "b", ""),
        ({"holdout_site": "hosp_b", "test_sites": ["hosp_c"]}, "ad", "b", "c"),
        ({"holdout_site": ["hosp_b"], "test_sites": ["hosp_c", "hosp_d"]}, "a", "b", "cd"),
    ],
)
def test_the_site_pool_partition_equals_the_retired_python_one(
    kw, train, val, test, tmp_path
) -> None:
    sink = SiteSplitSink()
    tr, va = _pool_split(tmp_path, _split(type="loso", **kw), sink)
    full = lambda sites: [f"{s}{i}" for s in sites for i in range(3)]  # noqa: E731
    assert (_ids(tr), _ids(va), _ids(sink.test_records)) == (full(train), full(val), full(test))


def test_caps_keep_the_first_subjects_in_index_order(tmp_path) -> None:
    split = _split(type="loso", holdout_site="hosp_b", max_train_subjects=2, max_val_subjects=1)
    tr, va = _pool_split(tmp_path, split, SiteSplitSink())
    assert (_ids(tr), _ids(va)) == (["a0", "c0"], ["b0"])


def test_train_sites_beside_test_sites_is_refused(tmp_path) -> None:
    """Behaviour change: Python dropped the test sites after the train_sites filter and held
    nothing out."""
    split = _split(type="loso", holdout_site="hosp_b", train_sites=["hosp_a"], test_sites=["hosp_c"])
    with pytest.raises(ValueError, match="outside train_values"):
        _pool_split(tmp_path, split, SiteSplitSink())


# --- site_split_config ---------------------------------------------------------------


def _data(dataset_type="kspace", **split) -> DataConfigStub:
    cfg = DataConfigStub(dataset_type=dataset_type)
    cfg.split = _split(**split)
    return cfg


class _Copyable(DataConfigStub):
    def model_copy(self, *, update):
        out = _Copyable(dataset_type=self.dataset_type)
        out.split = update["split"]
        return out


def test_an_evaluation_build_serves_its_manifest_whole() -> None:
    cfg = _Copyable(dataset_type="kspace")
    cfg.split = _split(test_sites=["hosp_c"], few_shot={"num_subjects": 1, "seed": 0})
    out = site_split_config(cfg, SplitRole.EVALUATION, pre_split=True, paired_route=False)
    assert (out.split.test_sites, out.split.few_shot) == (None, None)
    assert cfg.split.test_sites == ["hosp_c"]


def test_a_training_build_gets_the_config_back_unchanged() -> None:
    cfg = _data(test_sites=["hosp_c"])
    assert site_split_config(cfg, SplitRole.TRAINING, pre_split=True, paired_route=False) is cfg


def test_test_sites_on_a_route_without_a_pre_split_raises() -> None:
    with pytest.raises(SiteSplitError, match="manifest_roles"):
        site_split_config(
            _data(test_sites=["hosp_c"]), SplitRole.TRAINING, pre_split=False, paired_route=False
        )


def test_few_shot_on_a_self_indexed_type_raises_through_the_director_check() -> None:
    cfg = _data("npy_slice", few_shot={"num_subjects": 1, "seed": 0})
    with pytest.raises(FewShotError, match="npy_slice"):
        site_split_config(cfg, SplitRole.TRAINING, pre_split=False, paired_route=False)


def test_test_sites_on_the_paired_route_raises() -> None:
    with pytest.raises(SiteSplitError, match="paired"):
        site_split_config(
            _data("nifti_paired", test_sites=["hosp_c"]),
            SplitRole.TRAINING,
            pre_split=True,
            paired_route=True,
        )


def test_few_shot_schema_is_frozen_and_forbids_extras() -> None:
    with pytest.raises(ValueError):
        FewShotConfigSchema(num_subjects=1, seed=0, pool=3)


def test_caps_and_the_draw_are_one_crate_call_per_pre_split(monkeypatch) -> None:
    import spectramr.data.splits.resolve as resolve

    calls = []
    real = resolve.split_indices
    monkeypatch.setattr(resolve, "split_indices", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    split = _split(max_val_subjects=1, few_shot={"num_subjects": 2, "seed": 4})
    train, val = apply_site_split(split, list(TRAIN[:6]), list(VAL), SiteSplitSink())
    assert len(calls) == 1 and calls[0]["by"] == "indices"
    assert (len({r["subject_id"] for r in train}), val) == (2, [VAL[0]])


def test_only_the_pre_split_select_namespaces_identities_by_side(monkeypatch) -> None:
    """The one place a crate column carries ``train:``/``val:`` ids; the stamp carries bare ones."""
    import spectramr.data.splits.resolve as resolve

    columns = []
    real = resolve.split_indices
    monkeypatch.setattr(resolve, "split_indices", lambda *a, **k: columns.append(a[0]) or real(*a, **k))
    sink = SiteSplitSink()
    split = _split(few_shot={"num_subjects": 2, "seed": 4})
    apply_site_split(split, list(TRAIN[:6]), list(VAL), sink)
    (ids,) = (c["subject_id"] for c in columns)
    assert ids == [f"train:a{i}" for i in range(6)] + ["val:b0", "val:c1"]
    assert all(not s.startswith(("train:", "val:")) for s in sink.few_shot["selected"])


def test_a_subject_on_both_pre_split_sides_is_capped_per_side_not_refused() -> None:
    # The overlap is the split guard's and the audit's to report, not the capping call's.
    shared = [_rec("a0", "hosp_b")]
    train, val = apply_site_split(
        _split(max_train_subjects=6, max_val_subjects=1), list(TRAIN[:6]), shared, None
    )
    assert (train, val) == (TRAIN[:6], shared)

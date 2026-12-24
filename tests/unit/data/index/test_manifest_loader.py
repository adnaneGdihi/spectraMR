"""``ManifestLoader.load_index``: every route reads manifest v1 through ``spectramr_io``.

The subject caps (``data.max_{train,val}_subjects``) are applied per side by
``partition_pre_split``.

The TorchIO ``SubjectsDataset`` builder is eager, so split size drives build
cost. ``max_{train,val}_subjects`` (the crate's ``caps``, reached through
``partition_pre_split``) lets smoke/debug runs truncate each split to a
handful of subjects so the build collapses from minutes to seconds. These
tests pin the cap semantics so the smoke wrapper's ``--max-subjects`` flag
stays load-bearing.
"""

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.manifest_v1 import ManifestRefusedError
from spectramr.data.splits.site_split_apply import partition_pre_split
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.manifest_v1 import build_m4raw_manifest, build_npy_manifest



def _capped(cfg, train, val):
    """The caps as the pre-split load sites apply them (``partition_pre_split``)."""
    return partition_pre_split(cfg.split, train, val, None, seed=0)


def _records(n: int, tag: str = "subj") -> list[dict]:
    return [{"subject_id": f"{tag}_{i}", "primary_path": f"/tmp/{tag}_{i}.h5"} for i in range(n)]


class TestApplySubjectCap:
    def test_none_caps_are_noop(self):
        cfg = SimpleNamespace(
            split=DataSplitConfigSchema(max_train_subjects=None, max_val_subjects=None)
        )
        train, val = _records(10), _records(5, "val")
        out_train, out_val = _capped(cfg, train, val)
        assert len(out_train) == 10
        assert len(out_val) == 5

    def test_caps_truncate_each_split(self):
        cfg = SimpleNamespace(split=DataSplitConfigSchema(max_train_subjects=4, max_val_subjects=2))
        train, val = _records(10), _records(5, "val")
        out_train, out_val = _capped(cfg, train, val)
        assert len(out_train) == 4
        assert len(out_val) == 2

    def test_cap_larger_than_split_keeps_all(self):
        cfg = SimpleNamespace(
            split=DataSplitConfigSchema(max_train_subjects=100, max_val_subjects=100)
        )
        train, val = _records(10), _records(5, "val")
        out_train, out_val = _capped(cfg, train, val)
        assert len(out_train) == 10
        assert len(out_val) == 5

    def test_cap_is_idempotent(self):
        cfg = SimpleNamespace(split=DataSplitConfigSchema(max_train_subjects=4, max_val_subjects=2))
        train, val = _records(10), _records(5, "val")
        once_t, once_v = _capped(cfg, train, val)
        twice_t, twice_v = _capped(cfg, once_t, once_v)
        assert len(twice_t) == 4
        assert len(twice_v) == 2

    def test_keeps_leading_records_in_order(self):
        cfg = SimpleNamespace(
            split=DataSplitConfigSchema(max_train_subjects=3, max_val_subjects=None)
        )
        train = _records(10)
        out_train, _ = _capped(cfg, train, [])
        assert out_train == train[:3]

    def test_a_config_without_the_split_block_raises(self):
        """Renamed and inverted from ``test_missing_attrs_are_noop``.

        That test asserted a config lacking the cap attributes must not crash,
        which is the same defensiveness that made phase 9a's rename invisible:
        the caps are DECLARED fields on a sub-block with a ``default_factory``,
        so every real ``DataConfigSchema`` has them. A stand-in that does not is
        a stand-in of a shape nothing produces, and swallowing that silently
        retires the cap -- the smoke wrapper's ``--override
        data.split.max_train_subjects`` would stop taking effect with no symptom
        beyond a slow build.

        Kept as a raise rather than deleted: it is the one place that documents
        why the read is unguarded.
        """
        with pytest.raises(AttributeError):
            _capped(SimpleNamespace(), _records(7), _records(3))


# ── the pool route: the crate splits while it reads ────────────────────────


def _subjects(records) -> set[str]:
    return {r["subject_id"] for r in records}


def _pool(path, **kw):
    return DataConfigStub(
        dataset_type="kspace", index_path=str(path), validation_index_path=None, **kw
    )


class TestPoolRoute:
    def test_a_random_split_keeps_each_subject_on_one_side(self, tmp_path):
        out = ManifestLoader.load_index(
            _pool(
                build_npy_manifest(tmp_path, subjects=8),
                split_strategy="random",
                validation_split=0.25,
            ),
            seed=0,
        )
        assert out.train and out.val and not out.test
        assert not _subjects(out.train) & _subjects(out.val)
        assert len(out.train) + len(out.val) == 16

    @pytest.mark.parametrize("subject", [None, ""])
    def test_a_row_without_a_subject_id_is_refused_naming_the_manifest_and_row(
        self, tmp_path, subject
    ):
        import json

        path = build_npy_manifest(tmp_path, subjects=3)
        doc = json.loads(path.read_text())
        if subject is None:
            del doc["records"][2]["subject_id"]
        else:
            doc["records"][2]["subject_id"] = subject
        path.write_text(json.dumps(doc))
        named = r"manifest\.json.*records\[2\]\.subject_id"
        with pytest.raises(ManifestRefusedError, match=named):
            ManifestLoader.load_index(_pool(path, split_strategy="random"), seed=0)

    def test_a_random_split_with_enable_test_split_carves_a_seeded_test_side(self, tmp_path):
        """A pool manifest with no test hint: the crate carves test_split from it, by subject."""
        cfg = _pool(
            build_npy_manifest(tmp_path, subjects=20),
            split_strategy="random",
            validation_split=0.2,
            enable_test_split=True,
            test_split=0.2,
        )
        out = ManifestLoader.load_index(cfg, seed=3)
        sides = [_subjects(x) for x in (out.train, out.val, out.test)]
        # The crate takes test_split of the subjects, then validation_fraction of the rest.
        assert [len(s) for s in sides] == [13, 3, 4]
        assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])
        assert out.partition.index[0]["strategy"]["test_fraction"] == 0.2
        assert out.partition.seed == 3 and out.partition.to_json()["seed"] == 3
        assert ManifestLoader.load_index(cfg, seed=3).partition.subjects == out.partition.subjects

    def test_a_random_split_without_enable_test_split_carves_no_test(self, tmp_path):
        cfg = _pool(
            build_npy_manifest(tmp_path, subjects=10),
            split_strategy="random",
            validation_split=0.2,
            test_split=0.3,
        )
        assert not ManifestLoader.load_index(cfg, seed=0).test

    def test_a_carve_with_no_test_record_is_refused(self, tmp_path):
        cfg = _pool(
            build_npy_manifest(tmp_path, subjects=10),
            split_strategy="random",
            validation_split=0.2,
            enable_test_split=True,
            test_split=0.0,
        )
        named = r"manifest\.json.*no record in a test_split=0\.0 carve"
        with pytest.raises(ValueError, match=named):
            ManifestLoader.load_index(cfg, seed=0)

    def test_the_stamp_carries_the_crate_provenance(self, tmp_path):
        path = build_npy_manifest(tmp_path)
        out = ManifestLoader.load_index(
            _pool(path, split_strategy="random", validation_split=0.25), 5
        )
        (index,) = out.partition.index
        assert index["source_path"].endswith("manifest.json")
        assert index["seed"] == 5 and index["crate_version"]
        assert out.partition.manifest_digest == index["manifest_digest"]
        assert out.partition.route == "manifest"

    def test_one_seed_gives_one_split(self, tmp_path):
        cfg = _pool(
            build_npy_manifest(tmp_path, subjects=10), split_strategy="random", validation_split=0.3
        )
        a, b = (ManifestLoader.load_index(cfg, 11) for _ in range(2))
        assert [r["file_id"] for r in a.val] == [r["file_id"] for r in b.val]

    def test_a_single_subject_random_split_raises(self, tmp_path):
        cfg = _pool(
            build_npy_manifest(tmp_path, subjects=1), split_strategy="random", validation_split=0.2
        )
        with pytest.raises(ValueError):
            ManifestLoader.load_index(cfg, 0)

    def test_the_contrast_filter_narrows_before_the_split(self, tmp_path):
        build_npy_manifest(tmp_path, subjects=4, contrast="FLAIR")
        both = build_npy_manifest(tmp_path, subjects=4, contrast="T1w")  # rescans both
        cfg = _pool(both, split_strategy="random", validation_split=0.25, contrasts=["t1w"])
        out = ManifestLoader.load_index(cfg, 0)
        assert all("T1W" in r["file_id"].upper() for r in out.train + out.val)
        assert len(out.train) + len(out.val) == 8

    def test_a_manifest_split_reads_the_hints_and_refuses_a_manifest_without_them(self, tmp_path):
        cfg = _pool(build_npy_manifest(tmp_path), split_strategy="manifest")
        with pytest.raises(ValueError, match="hint"):
            ManifestLoader.load_index(cfg, 0)


def _m4raw(tmp_path, splits=("train", "train", "val", "test")):
    files = [(split, f"20220610{i:02d}", "T1", 1) for i, split in enumerate(splits, start=1)]
    return build_m4raw_manifest(tmp_path, files)


class TestHintTestSide:
    """``split.type: manifest`` + ``enable_test_split`` declares the hint's test side (2026-12-17)."""

    def test_the_hint_test_side_is_served_as_the_test_set(self, tmp_path):
        cfg = _pool(_m4raw(tmp_path), split_strategy="manifest", enable_test_split=True)
        out = ManifestLoader.load_index(cfg, 0)
        assert [r["split_hint"] for r in out.test] == ["test"]
        assert {r["split_hint"] for r in out.train} == {"train"}
        assert not _subjects(out.test) & _subjects(out.train + out.val)

    def test_a_declared_test_side_the_manifest_does_not_carry_raises(self, tmp_path):
        cfg = _pool(
            _m4raw(tmp_path, ("train", "train", "val")),
            split_strategy="manifest",
            enable_test_split=True,
        )
        with pytest.raises(ValueError, match="no record hinted 'test'"):
            ManifestLoader.load_index(cfg, 0)

    def test_without_the_flag_a_missing_test_side_is_not_an_error(self, tmp_path):
        cfg = _pool(_m4raw(tmp_path, ("train", "train", "val")), split_strategy="manifest")
        assert not ManifestLoader.load_index(cfg, 0).test


def _m4raw_pool(path, **kw):
    return DataConfigStub(
        dataset_type="m4raw", index_path=str(path), validation_index_path=None, **kw
    )


class TestNamingRule:
    """``dataset_type: m4raw`` reads under the crate's ``naming="m4raw"``; others ``release``."""

    def _patients(self, tmp_path):
        files = [("train", f"20220610{p:02d}", c, 1) for p in range(1, 9) for c in ("T1", "T2")]
        return build_m4raw_manifest(tmp_path, files)

    def test_an_m4raw_pool_is_split_under_the_m4raw_rule_and_stamps_it(self, tmp_path):
        cfg = _m4raw_pool(self._patients(tmp_path), split_strategy="random", validation_split=0.25)
        out = ManifestLoader.load_index(cfg, 0)
        assert out.partition.index[0]["naming"] == "m4raw"
        assert not _subjects(out.train) & _subjects(out.val)

    def test_any_other_type_is_split_under_the_release_rule(self, tmp_path):
        cfg = _pool(self._patients(tmp_path), split_strategy="random", validation_split=0.25)
        assert ManifestLoader.load_index(cfg, 0).partition.index[0]["naming"] == "release"

    def test_an_m4raw_pool_whose_names_name_no_patient_is_refused(self, tmp_path):
        """Planted: ``sub-0N_*.npy`` names split under ``release`` and are refused under ``m4raw``."""
        path = build_npy_manifest(tmp_path, subjects=4)
        ManifestLoader.load_index(_pool(path, split_strategy="random", validation_split=0.25), 0)
        ManifestLoader.clear_cache()
        cfg = _m4raw_pool(path, split_strategy="random", validation_split=0.25)
        with pytest.raises(ManifestRefusedError, match=r"manifest\.json"):
            ManifestLoader.load_index(cfg, 0)

    def test_a_narrowed_m4raw_pool_passes_the_rule_and_the_file_names(self, tmp_path, monkeypatch):
        """Planted: the narrowed route split without the file column or under ``release``."""
        import spectramr.data.index.manifest_loader as loader

        seen = []
        real = loader.split_by_strategy

        def spy(records, columns, strategy, seed, select=None, *, naming):
            seen.append((naming, columns.get("relative_path")))
            return real(records, columns, strategy, seed, select, naming=naming)

        monkeypatch.setattr(loader, "split_by_strategy", spy)
        cfg = _m4raw_pool(
            self._patients(tmp_path), split_strategy="random", validation_split=0.25,
            contrasts=["T1"],
        )
        out = ManifestLoader.load_index(cfg, 0)
        ((naming, names),) = seen
        assert naming == "m4raw" and len(names) == len(out.train) + len(out.val) == 8
        assert all(n.endswith(".h5") for n in names)


class TestSiteHoldout:
    PATTERN = r"sub-\d+_(?P<site>hosp[ab])_\d+"

    def _sited(self, tmp_path, holdout):
        build_npy_manifest(tmp_path, subjects=4, contrast="hospa")
        path = build_npy_manifest(tmp_path, subjects=2, contrast="hospb", start=5)
        cfg = _pool(path)
        cfg.split = cfg.split.model_copy(
            update={"holdout_site": holdout, "site_file_name_pattern": self.PATTERN}
        )
        return cfg

    def test_holdout_matching_a_site_partitions(self, tmp_path):
        out = ManifestLoader.load_index(self._sited(tmp_path, "hospb"), 0)
        assert _subjects(out.val) == {"sub-05", "sub-06"}
        assert _subjects(out.train) == {"sub-01", "sub-02", "sub-03", "sub-04"}

    @pytest.mark.parametrize(
        ("knob", "value"),
        [("holdout_site", "hospb"), ("test_sites", ["hospb"]), ("train_sites", ["hospa"])],
    )
    def test_a_site_knob_under_split_type_manifest_raises(self, tmp_path, knob, value):
        """The planted violation: the hints own a 'manifest' split, so a site knob cannot apply."""
        cfg = self._sited(tmp_path, None)
        cfg.split = cfg.split.model_copy(update={"type": "manifest", knob: value})
        with pytest.raises(ValueError, match="not applied under 'manifest'"):
            ManifestLoader.load_index(cfg, 0)

    def test_holdout_matching_no_site_raises(self, tmp_path):
        """The planted violation: no record carries the holdout site."""
        with pytest.raises(ValueError, match="nowhere"):
            ManifestLoader.load_index(self._sited(tmp_path, "nowhere"), 0)


class TestTwoManifests:
    def test_train_and_val_come_from_their_own_files(self, tmp_path):
        train = build_npy_manifest(tmp_path / "t", subjects=3)
        val = build_npy_manifest(tmp_path / "v", subjects=2)
        cfg = DataConfigStub(
            dataset_type="kspace", index_path=str(train), validation_index_path=str(val)
        )
        out = ManifestLoader.load_index(cfg, 0)
        assert (len(out.train), len(out.val)) == (6, 4)
        assert out.partition.route == "manifest_files"
        assert len(out.partition.index) == 2

    def test_the_capped_sides_are_served_and_logged_once(self, tmp_path, caplog):
        train = build_npy_manifest(tmp_path / "t", subjects=3)
        val = build_npy_manifest(tmp_path / "v", subjects=2)
        cfg = DataConfigStub(
            dataset_type="kspace",
            index_path=str(train),
            validation_index_path=str(val),
            max_train_subjects=1,
        )
        with caplog.at_level("INFO", logger="spectramr.data.index.manifest_loader"):
            out = ManifestLoader.load_index(cfg, 0)
        assert len({r["subject_id"] for r in out.train}) == 1
        lines = [r.getMessage() for r in caplog.records if "[DATASET]" in r.getMessage()]
        assert lines == [f"[DATASET] manifest_files split: train={len(out.train)} val=4 test=0"]

    def test_a_missing_validation_manifest_is_refused_by_name(self, tmp_path):
        cfg = DataConfigStub(
            dataset_type="kspace",
            index_path=str(build_npy_manifest(tmp_path)),
            validation_index_path=str(tmp_path / "gone.json"),
        )
        with pytest.raises(ManifestRefusedError, match=r"validation_index_path.*gone\.json"):
            ManifestLoader.load_index(cfg, 0)


class TestRefusals:
    def test_no_manifest_and_no_directory_is_refused(self, tmp_path):
        cfg = DataConfigStub(dataset_type="kspace", index_path=None, validation_index_path=None)
        with pytest.raises(ManifestRefusedError, match="regenerate_manifests"):
            ManifestLoader.load_index(cfg, 0)

    def test_an_older_manifest_is_refused_naming_the_knob(self, tmp_path):
        old = tmp_path / "v3.json"
        old.write_text('{"manifest_version": "3.0", "data_root": "", "records": []}')
        with pytest.raises(ManifestRefusedError, match=r"data\.source\.index_path.*v3\.json"):
            ManifestLoader.load_index(_pool(old), 0)

    def test_a_pickle_index_is_refused(self, tmp_path):
        pkl = tmp_path / "index.pkl"
        pkl.write_bytes(b"\x80\x04N.")
        with pytest.raises(ManifestRefusedError, match="pickle"):
            ManifestLoader.load_index(_pool(pkl), 0)


class TestSplitRecords:
    def test_self_indexed_records_split_by_subject(self):
        items = [{"subject_id": f"s{i // 2}", "primary_path": f"{i}.h5"} for i in range(10)]
        cfg = DataConfigStub(dataset_type="kspace", split_strategy="random", validation_split=0.4)
        train, val = ManifestLoader.split_records(items, cfg, 0)
        assert train and val and not _subjects(train) & _subjects(val)
        assert len(train) + len(val) == 10

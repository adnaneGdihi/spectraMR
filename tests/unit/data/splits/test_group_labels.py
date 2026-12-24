"""D12 group labels (SPEC-LIFECYCLE-001): resolution, vocabulary, tagging and the plants.

The green characterization block pins today's state the prototypes depend on: a manifest v1
record's site is its ``site`` column only (never a vendor), the keys a v1 record carries, and the
``data.expose`` id defaults.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import pytest

from spectramr.config.schemas.data.expose import DataExposeConfigSchema
from spectramr.config.schemas.enums import GroupAxis
from spectramr.data.index.manifest_v1 import records_from_columns
from spectramr.data.splits.group_labels import (
    AXIS_SOURCES,
    DEFAULT_REQUIRED_AXES,
    OUT_OF_VOCABULARY,
    GroupLabelError,
    GroupTaggedDataset,
    GroupTuple,
    GroupVocabulary,
    build_group_vocabulary,
    group_indices_by_path,
    require_group_tuple,
)

_T3_SIEMENS = GroupTuple(3.0, "siemens", "leiden", "t1", None, "brain")
_T064_HYPER = GroupTuple(0.064, "hyperfine", "leiden", "t1", None, "brain")
_NONE = GroupTuple(None, None, None, None, None, None)


def _parse_one(tmp_path: Path, columns: dict) -> dict:
    """One loader record from the crate's v1 record columns (a manifest has no vendor column)."""
    (record,) = records_from_columns({"path": ["a.h5"], **{k: [v] for k, v in columns.items()}},
                                     tmp_path)
    return record


class _Items:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.marker = "inner"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        return {"source_path": self.paths[i]}


# --- characterization (green, today's behaviour) -----------------------------------------


def test_a_v1_record_without_a_site_column_has_no_site(tmp_path: Path) -> None:
    record = _parse_one(tmp_path, {"site": None})
    assert (record.get("metadata") or {}).get("site") is None


def test_the_v1_site_column_is_the_record_site(tmp_path: Path) -> None:
    assert _parse_one(tmp_path, {"site": "leiden"})["metadata"]["site"] == "leiden"


def test_a_v1_record_carries_no_vendor_anatomy_or_pathology(tmp_path: Path) -> None:
    record = _parse_one(tmp_path, {"contrast": "T1w"})
    assert not {"vendor", "systemVendor", "anatomy", "pathology"} & set(record)


def test_expose_site_and_scanner_ids_default_off() -> None:
    expose = DataExposeConfigSchema()
    assert expose.site_id is False and expose.scanner_id is False


def test_pathology_has_no_record_source() -> None:
    assert AXIS_SOURCES[GroupAxis.PATHOLOGY] == ()


# --- declarations (green) ----------------------------------------------------------------


def test_group_tuple_fields_follow_the_axis_order() -> None:
    assert GroupTuple._fields == (
        "field_strength_t",
        "vendor",
        "site",
        "contrast",
        "pathology",
        "anatomy",
    )
    assert issubclass(GroupLabelError, ValueError)


def test_axis_sources_cover_every_axis_and_never_read_system_vendor() -> None:
    assert list(AXIS_SOURCES) == list(GroupAxis)
    assert not any("systemVendor" in k for keys in AXIS_SOURCES.values() for k in keys)
    assert AXIS_SOURCES[GroupAxis.SITE] == ("metadata.site",)


def test_default_required_axes_is_empty() -> None:
    assert DEFAULT_REQUIRED_AXES == ()


def test_vocabulary_is_sorted_deduplicated_and_order_independent() -> None:
    a = GroupVocabulary.from_tuples([_T3_SIEMENS, _NONE, _T064_HYPER, _T3_SIEMENS])
    b = GroupVocabulary.from_tuples([_T064_HYPER, _T3_SIEMENS, _NONE])
    assert a == b and len(a) == 3
    assert a.tuples == (_NONE, _T064_HYPER, _T3_SIEMENS)
    assert [a.index_of(t) for t in a.tuples] == [0, 1, 2]


def test_out_of_vocabulary_is_minus_one() -> None:
    vocab = GroupVocabulary.from_tuples([_T3_SIEMENS])
    assert OUT_OF_VOCABULARY == -1
    assert vocab.index_of(_T064_HYPER) == -1


def test_vocabulary_rejects_unsorted_duplicate_nan_and_foreign_tuples() -> None:
    with pytest.raises(ValueError, match="strictly sorted"):
        GroupVocabulary((_T3_SIEMENS, _T064_HYPER))
    with pytest.raises(ValueError, match="strictly sorted"):
        GroupVocabulary((_T3_SIEMENS, _T3_SIEMENS))
    with pytest.raises(GroupLabelError, match="NaN"):
        GroupVocabulary((_T3_SIEMENS._replace(field_strength_t=math.nan),))
    with pytest.raises(TypeError):
        GroupVocabulary(((3.0, "siemens", None, None, None, None),))  # type: ignore[arg-type]


def test_vocabulary_survives_pickling_and_deepcopy() -> None:
    import copy

    vocab = GroupVocabulary.from_tuples([_T3_SIEMENS, _T064_HYPER])
    for clone in (pickle.loads(pickle.dumps(vocab)), copy.deepcopy(vocab)):
        assert clone == vocab and clone.index_of(_T3_SIEMENS) == vocab.index_of(_T3_SIEMENS)


def test_tagged_dataset_delegates_and_survives_pickling() -> None:
    ds = GroupTaggedDataset(_Items(["/a.h5"]), {"/a.h5": 0})
    clone = pickle.loads(pickle.dumps(ds))
    assert len(clone) == 1 and clone.marker == "inner"
    assert clone.group_index_by_path == {"/a.h5": 0}


# --- planted violations (D12 implemented; the parsed-site plant waits for the site decision) --


def test_record_key_wins_over_constant() -> None:
    record = {"primary_path": "/a.h5", "vendor": "ge"}
    got = require_group_tuple(record, [GroupAxis.VENDOR], {"vendor": "siemens"})
    assert got.vendor == "ge"


def test_constant_fills_an_axis_the_record_lacks() -> None:
    got = require_group_tuple({"primary_path": "/a.h5"}, [GroupAxis.FIELD], {"field": 0.064})
    assert got.field_strength_t == 0.064


def test_missing_axis_without_constant_raises_naming_record_and_axis() -> None:
    with pytest.raises(GroupLabelError, match=r"(?s)/a\.h5.*contrast|contrast.*/a\.h5"):
        require_group_tuple({"primary_path": "/a.h5"}, [GroupAxis.CONTRAST], {})


def test_top_level_system_vendor_does_not_satisfy_site() -> None:
    with pytest.raises(GroupLabelError, match="site"):
        require_group_tuple({"primary_path": "/a.h5", "systemVendor": "GE"}, [GroupAxis.SITE], {})


def test_nested_system_vendor_does_not_satisfy_site() -> None:
    record = {"primary_path": "/a.h5", "metadata": {"systemVendor": "GE"}}
    with pytest.raises(GroupLabelError, match="site"):
        require_group_tuple(record, [GroupAxis.SITE], {})


def test_a_v1_record_without_a_site_does_not_satisfy_site(tmp_path: Path) -> None:
    record = _parse_one(tmp_path, {"site": None})
    with pytest.raises(GroupLabelError, match=r"(?s)site.*systemVendor is not a site"):
        require_group_tuple(record, [GroupAxis.SITE], {})


def test_site_axis_is_the_site_resolver_case_folded() -> None:
    record = {"primary_path": "/a.h5", "metadata": {"site": "Hosp_A"}}
    assert require_group_tuple(record, [GroupAxis.SITE], {}).site == "hosp_a"


def test_site_axis_reads_the_declared_file_name_rule_then_the_constant() -> None:
    record = {"primary_path": "/d/hosp_b_sub01.h5"}
    got = require_group_tuple(
        record, [GroupAxis.SITE], {}, site_file_name_pattern=r"(?P<site>.+)_sub\d+"
    )
    assert got.site == "hosp_b"
    assert require_group_tuple(record, [GroupAxis.SITE], {"site": "Hosp_C"}).site == "hosp_c"


def test_requiring_pathology_raises_because_nothing_produces_it() -> None:
    with pytest.raises(GroupLabelError, match="pathology"):
        require_group_tuple({"primary_path": "/a.h5"}, [GroupAxis.PATHOLOGY], {})


def test_non_numeric_field_strength_raises() -> None:
    record = {"primary_path": "/a.h5", "field_strength": "3T"}
    with pytest.raises(GroupLabelError, match="field"):
        require_group_tuple(record, [GroupAxis.FIELD], {})


def test_default_required_axes_never_raise() -> None:
    got = require_group_tuple({"primary_path": "/a.h5"}, DEFAULT_REQUIRED_AXES, {})
    assert got == _NONE


def test_non_empty_axes_raise_on_the_first_record_lacking_a_source() -> None:
    records = [
        {"primary_path": "/ok.h5", "vendor": "ge"},
        {"primary_path": "/first_bad.h5"},
        {"primary_path": "/second_bad.h5"},
    ]
    with pytest.raises(GroupLabelError, match="first_bad") as info:
        build_group_vocabulary(records, [GroupAxis.VENDOR], {})
    assert "second_bad" not in str(info.value)


def test_vocabulary_from_records_ignores_record_order() -> None:
    records = [
        {"primary_path": "/a.h5", "vendor": "siemens"},
        {"primary_path": "/b.h5", "vendor": "ge"},
        {"primary_path": "/c.h5", "vendor": "siemens"},
    ]
    forward = build_group_vocabulary(records, [GroupAxis.VENDOR], {})
    assert forward == build_group_vocabulary(records[::-1], [GroupAxis.VENDOR], {})


def test_indices_key_record_and_staged_paths_and_mark_unseen_tuples() -> None:
    records = [
        {"primary_path": "/raw/a.h5", "vendor": "ge"},
        {"primary_path": "/raw/b.h5", "vendor": "philips"},
    ]
    vocab = GroupVocabulary.from_tuples([_NONE._replace(vendor="ge")])
    got = group_indices_by_path(
        records, [Path("/node/a.h5"), Path("/node/b.h5")], vocab, [GroupAxis.VENDOR], {}
    )
    assert got == {"/raw/a.h5": 0, "/node/a.h5": 0, "/raw/b.h5": -1, "/node/b.h5": -1}


def test_unknown_path_at_getitem_raises() -> None:
    ds = GroupTaggedDataset(_Items(["/stranger.h5"]), {"/a.h5": 0})
    with pytest.raises(KeyError, match="stranger"):
        ds[0]


def test_known_path_gets_a_long_scalar_group_index() -> None:
    import torch

    item = GroupTaggedDataset(_Items(["/a.h5"]), {"/a.h5": 2})[0]
    assert item["group_index"].dtype == torch.long and item["group_index"].shape == ()
    assert int(item["group_index"]) == 2


# --- the queue route carries group_index on plane subjects ----------------------------------


@pytest.mark.parametrize("workers", [0, 2])
def test_a_plane_queue_batch_carries_group_index(monkeypatch, workers: int) -> None:
    """The director's queue route over a tagged plane dataset: every patch keeps its subject's group."""
    pytest.importorskip("spectramr_io")
    import torch

    import spectramr.data.plane as plane
    from spectramr.core import seeding
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.builders.train_route import TrainLoaderRequest
    from spectramr.data.plane.director_build import build_plane_train_loader
    from tests.unit.data.plane.test_director_build import _queue_config
    from tests.unit.data.plane.test_loader_kwargs import _plan
    from tests.unit.data.plane_spec._settings import make_settings

    settings = make_settings(
        data__collation={"strategy": "image"},
        data__sampling={"patch_size": [16, 16, 1], "samples_per_volume": 2, "queue_length": 8},
        data__loader={"batch_size": 3},
    )
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(settings))
    subjects = [
        plane.Subject(
            input=plane.ScalarImage(tensor=torch.rand(1, 16, 16, 1)),
            target=plane.ScalarImage(tensor=torch.rand(1, 16, 16, 1)),
            source_path=f"/v/{i}.h5",
        )
        for i in range(4)
    ]
    groups = {f"/v/{i}.h5": i % 2 for i in range(4)}
    tagged = GroupTaggedDataset(plane.SubjectsDataset(subjects), groups)
    request = TrainLoaderRequest(
        config=settings, data_config=settings.data, dataset=tagged, loader_patch=(16, 16, 1),
        num_workers=0, pin_memory=False, persistent=False, prefetch=2, shuffle=True,
        group_sampler=None, slice_sampler=lambda: None,
        queue_config=_queue_config(settings, workers=workers),
    )  # fmt: skip
    loader = build_plane_train_loader("queue", request, plan=_plan(workers, 0))
    batches = list(loader)
    assert batches and all(b["group_index"].dtype == torch.long for b in batches)
    seen = {(p, int(g)) for b in batches for p, g in zip(b["source_path"], b["group_index"], strict=True)}
    assert seen and all(groups[p] == g for p, g in seen)
    assert isinstance(tagged[0], plane.Subject)

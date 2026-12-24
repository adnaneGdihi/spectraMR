"""Route tagging for ``data.groups`` (SPEC-LIFECYCLE-001 D12): wrap, read indices without decode."""

import json
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

from spectramr.config.schemas.data.groups import DataGroupsConfigSchema
from spectramr.data.splits.group_labels import GroupLabelError, GroupTaggedDataset
from spectramr.data.splits.group_tagging import (
    declared_group_vocabulary,
    groups_provenance,
    m4raw_sample_paths,
    tag_splits_with_groups,
    universal_sample_paths,
)

_VENDOR = DataGroupsConfigSchema(required_axes=["vendor"])


class _Indexed(Dataset):
    """A dataset with a live ``index`` that counts decodes."""

    def __init__(self, records: list[dict]) -> None:
        self.index = records
        self.decodes = 0

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict:
        self.decodes += 1
        return {"source_path": self.index[index]["primary_path"]}


def _records(*vendors: str) -> list[dict]:
    return [{"primary_path": f"/n/{i}.h5", "vendor": v} for i, v in enumerate(vendors)]


def _tag(groups=_VENDOR, train=("siemens", "ge", "siemens"), val=("ge",)):
    tr, va = (
        _records(*train),
        [{**r, "primary_path": "/v" + r["primary_path"]} for r in _records(*val)],
    )
    return tag_splits_with_groups(
        groups, _Indexed(tr), _Indexed(va), tr, va, universal_sample_paths
    )


def test_the_default_returns_the_datasets_untouched() -> None:
    tr, va = _Indexed([]), _Indexed([])
    assert tag_splits_with_groups(
        DataGroupsConfigSchema(), tr, va, [], [], universal_sample_paths
    ) == (tr, va)
    assert (
        declared_group_vocabulary(SimpleNamespace(groups=DataGroupsConfigSchema()), tr, va) is None
    )


def test_both_splits_share_one_vocabulary_over_train_and_val() -> None:
    tr, va = _tag(train=("siemens",), val=("ge",))
    assert tr.group_vocabulary is va.group_vocabulary and len(tr.group_vocabulary) == 2
    assert tr.group_indices().tolist() == [1] and va.group_indices().tolist() == [0]


def test_group_indices_agree_with_getitem_and_decode_nothing() -> None:
    tr, _ = _tag()
    got = tr.group_indices()
    assert tr.dataset.decodes == 0
    assert got.dtype == torch.long and got.shape == (3,)
    assert got.tolist() == [int(tr[i]["group_index"]) for i in range(len(tr))]


def test_the_queue_patch_filter_prunes_the_wrapped_records() -> None:
    from spectramr.data.plane_spec.queue_guards import filter_patch_compatible_subjects

    big, small = (1, 2, 32, 32), (1, 2, 8, 8)
    recs = [
        {"primary_path": f"/n/{i}.h5", "vendor": v, "shape": s}
        for i, (v, s) in enumerate([("ge", big), ("siemens", small), ("siemens", big)])
    ]
    tr, _ = tag_splits_with_groups(
        _VENDOR, _Indexed(recs), _Indexed([]), recs, [], universal_sample_paths
    )
    assert filter_patch_compatible_subjects(tr, (16, 16)) is tr
    assert len(tr) == 2 and len(tr.dataset.index) == 2 and "index" not in vars(tr)
    assert tr.group_indices().tolist() == [0, 1]


def test_group_indices_need_a_path_reader() -> None:
    with pytest.raises(TypeError, match="sample_paths"):
        GroupTaggedDataset(_Indexed([]), {}).group_indices()


def test_a_record_missing_a_required_axis_raises_at_tagging() -> None:
    tr = [{"primary_path": "/n/a.h5"}]
    with pytest.raises(GroupLabelError, match="vendor"):
        tag_splits_with_groups(_VENDOR, _Indexed(tr), _Indexed([]), tr, [], universal_sample_paths)


def test_an_m4raw_group_whose_repetitions_disagree_raises_at_tagging() -> None:
    files = [
        {"primary_path": "/r1.h5", "vendor": "ge"},
        {"primary_path": "/r2.h5", "vendor": "siemens"},
    ]
    groups = [{"paths": ["/r1.h5", "/r2.h5"]}]
    with pytest.raises(GroupLabelError, match="different groups"):
        tag_splits_with_groups(
            _VENDOR, _Indexed(groups), _Indexed([]), files, [], m4raw_sample_paths
        )


def test_m4raw_paths_cover_every_repetition_or_the_first_target() -> None:
    assert m4raw_sample_paths({"paths": ["/a", "/b"]}) == ("/a", "/b")
    assert m4raw_sample_paths({"source": ["/s"], "target": ["/t0", "/t1"]}) == ("/t0",)


def test_declared_axes_on_an_untagged_route_raise() -> None:
    cfg = SimpleNamespace(groups=_VENDOR, dataset_type="npy_slice")
    with pytest.raises(ValueError, match="npy_slice"):
        declared_group_vocabulary(cfg, _Indexed([]), _Indexed([]))


def test_declared_vocabulary_and_its_json_stamp() -> None:
    tr, va = _tag()
    vocab = declared_group_vocabulary(SimpleNamespace(groups=_VENDOR), tr, va)
    assert vocab is not None
    stamp = groups_provenance(_VENDOR, vocab)
    assert json.loads(json.dumps(stamp)) == {
        "required_axes": ["vendor"],
        "constants": {},
        "num_groups": 2,
        "tuples": [[None, "ge", None, None, None, None], [None, "siemens", None, None, None, None]],
    }


def test_a_tagged_dataset_pickles_with_its_reader_and_vocabulary() -> None:
    tr, _ = _tag()
    clone = pickle.loads(pickle.dumps(tr))
    assert clone.group_vocabulary == tr.group_vocabulary
    assert torch.equal(clone.group_indices(), tr.group_indices())


def test_a_queue_patch_of_a_tagged_subject_keeps_group_index() -> None:
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane as plane

    class _Subjects(Dataset):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> plane.Subject:
            img = plane.ScalarImage(tensor=torch.zeros(1, 8, 8, 1))
            return plane.Subject(img=img, source_path="/a.h5")

    subject = GroupTaggedDataset(_Subjects(), {"/a.h5": 3})[0]
    with plane.draw_scope("patch", seed=1):
        patch = next(iter(plane.UniformSampler((4, 4, 1))(subject)))
    assert int(patch["group_index"]) == 3


def test_an_unbuilt_split_stays_unbuilt_and_its_records_still_join_the_vocabulary() -> None:
    tr, va = _records("siemens"), [{"primary_path": "/v/0.h5", "vendor": "ge"}]
    tagged, unbuilt = tag_splits_with_groups(
        _VENDOR, _Indexed(tr), None, tr, va, universal_sample_paths
    )
    assert unbuilt is None and isinstance(tagged, GroupTaggedDataset)
    vocab = declared_group_vocabulary(SimpleNamespace(groups=_VENDOR), tagged, None)
    assert vocab is not None and vocab is tagged.group_vocabulary and len(vocab) == 2


def test_an_unbuilt_splits_records_are_still_placed() -> None:
    va = [{"primary_path": "/v/a.h5"}]
    with pytest.raises(GroupLabelError, match="vendor"):
        tag_splits_with_groups(_VENDOR, _Indexed([]), None, [], va, universal_sample_paths)


def test_a_build_with_no_tagged_split_raises() -> None:
    cfg = SimpleNamespace(groups=_VENDOR, dataset_type="npy_slice")
    with pytest.raises(ValueError, match="npy_slice"):
        declared_group_vocabulary(cfg, None, _Indexed([]))

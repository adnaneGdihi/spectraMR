"""``SplitProvenance.to_json`` keeps the flat ``data_split`` layout stored runs carry."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from spectramr.data.splits.split_provenance import PartitionStamp, SplitProvenance

pytestmark = pytest.mark.unit


def _partition(**unpaired) -> PartitionStamp:
    return PartitionStamp(
        route="config_owned",
        strategy="subjects",
        index=({"manifest_digest": "ab" * 32, "crate_version": "0.1.0"},),
        records={"train": 2, "val": 1, "test": 1},
        subjects={"train": ["01"], "val": ["02"], "test": ["03"]},
        **unpaired,
    )


def test_an_empty_record_has_an_empty_json_form() -> None:
    assert SplitProvenance().to_json() == {}


def test_the_partition_keys_sit_at_the_root_in_their_stored_order() -> None:
    unpaired = {"unpaired_records": 3, "unpaired_held_out_dropped": 1, "unpaired_in_train": False}
    out = SplitProvenance(partition=_partition(**unpaired)).to_json()
    assert list(out) == [
        "route",
        "strategy",
        "index",
        "records",
        "subjects",
        "unpaired_records",
        "unpaired_held_out_dropped",
        "unpaired_in_train",
    ]
    assert out["unpaired_in_train"] is False  # a False count is recorded, only None is omitted


def test_every_stamp_follows_domains_and_the_partition_in_a_fixed_order() -> None:
    stamps = {f.name: {f.name: 1} for f in dataclasses.fields(SplitProvenance)}
    stamps["partition"] = _partition()
    out = SplitProvenance(**stamps).to_json()
    assert list(out) == [
        "domains",
        "route",
        "strategy",
        "index",
        "records",
        "subjects",
        "partition_seed",
        "loader_plan",
        "sites",
        "few_shot",
        "site_resolution",
        "split_hashes",
        "groups",
        "group_sampler",
        "declared_not_applied",
        "precision",
        "normalization",
        "noise_gate",
        "coils",
        "reader_cache",
        "dataset_route",
        "plane",
        "synthetic_draws",
        "mixed",
    ]


def test_the_dataset_route_cannot_shadow_the_partition_route() -> None:
    record = SplitProvenance(partition=_partition(), dataset_route={"name": "nifti_paired"})
    assert record.partition.route == "config_owned"
    assert record.to_json()["route"] == "config_owned"


def test_the_record_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        SplitProvenance().split_hashes = {}  # type: ignore[misc]


def test_the_partition_seed_is_recorded_when_set_and_omitted_when_none() -> None:
    assert "partition_seed" not in SplitProvenance().to_json()
    assert SplitProvenance(partition_seed=0).to_json() == {"partition_seed": 0}


_SRC = Path(__file__).resolve().parents[4] / "src" / "spectramr"
_OWNER = Path("data", "splits", "split_provenance.py")


def _unwritten(names: list[str], root: Path, owner: Path = _OWNER) -> list[str]:
    """The ``names`` no source file under ``root`` writes: a ``stamps["x"] =``, an ``x=``
    keyword (``replace``/constructor) or an ``"x":`` mapping key, outside the record's own module."""
    text = "\n".join(
        p.read_text(encoding="utf-8") for p in root.rglob("*.py") if p.relative_to(root) != owner
    )
    return [n for n in names if not re.search(rf'\["{n}"\]\s*=|\b{n}=|"{n}":', text)]


def test_every_stamp_the_record_declares_is_written_by_a_build() -> None:
    """A field nothing writes is an advertised stamp that is always absent (non-negotiable 8):
    ``split_grouping`` lost its one writer with the retired manifest-roles route."""
    names = [f.name for f in dataclasses.fields(SplitProvenance)]
    assert _unwritten(names, _SRC) == []


def test_the_writer_scan_flags_a_stamp_nothing_writes(tmp_path: Path) -> None:
    """Planted: one module writes each shape for ``a``/``b``/``c`` and declares ``d`` only in the
    owner module, which the scan does not count as a writer."""
    (tmp_path / "build.py").write_text('stamps["a"] = 1\nreplace(p, b={})\nout = {"c": 2}\n')
    (tmp_path / "owner.py").write_text("d = None\nstamps = {'d': 1}\n" 'x["d"] = 1\n')
    assert _unwritten(["a", "b", "c", "d"], tmp_path, owner=Path("owner.py")) == ["d"]
    assert not hasattr(SplitProvenance(), "split_grouping")

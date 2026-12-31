"""The pair writer: what is written is what the manifest names, on the pair's grid."""

import pytest
import torch

from spectramr.data.index.manifest_v1 import read_v1
from spectramr.data.reference_volume import load_reference_volume
from spectramr.data.synthetic_pairs import SyntheticPair, write_synthetic_pairs


def _pair(name, split):
    x = torch.rand(3, 8, 6)
    return SyntheticPair(
        name, f"person-{name}", x, x + 1.0, (5.0, 1.6, 1.5), "low", "high", split, "test"
    )


def test_the_manifest_leads_back_to_both_volumes(tmp_path):
    pairs = [_pair("a", "train"), _pair("b", "val")]
    manifest = write_synthetic_pairs(iter(pairs), tmp_path, "pairs.json")
    records = read_v1(manifest, knob="data.source.paired_manifest_path").records
    assert [(r["subject_id"], r["split_hint"]) for r in records] == [
        ("person-a", "train"),
        ("person-b", "val"),
    ]
    for pair, record in zip(pairs, records, strict=True):
        low = load_reference_volume(record["primary_path"])
        assert torch.equal(low["data"], pair.degraded)
        assert low["spacing_mm"] == pytest.approx((5.0, 1.6, 1.5))
        assert torch.equal(load_reference_volume(record["target_path"])["data"], pair.clean)


def test_no_pair_raises(tmp_path):
    with pytest.raises(ValueError, match="zero pairs"):
        write_synthetic_pairs(iter(()), tmp_path, "pairs.json")

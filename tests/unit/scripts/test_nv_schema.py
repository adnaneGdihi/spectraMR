"""Node-family naming and the JSON helpers of the native cluster-validation schema."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

NV = Path(__file__).resolve().parents[3] / "scripts" / "cluster" / "native_validation"
sys.path.insert(0, str(NV))
import nv_schema as S  # noqa: E402


@pytest.mark.parametrize(
    ("gpu", "family"),
    [
        ("Tesla V100-SXM2-32GB", "v100"),
        ("Tesla P100-PCIE-16GB", "p100"),
        ("NVIDIA L40S", "ada"),
        ("NVIDIA RTX 6000 Ada Generation", "ada"),
        ("NVIDIA GeForce RTX 4090", "ada"),
        (None, "cpu"),
        ("", "cpu"),
    ],
)
def test_node_family_maps_known_gpus(gpu, family):
    assert S.node_family(gpu) == family


def test_unknown_gpu_is_never_guessed_into_a_known_family():
    assert S.node_family("NVIDIA A100-SXM4-80GB") == "unknown:nvidia-a100-sxm4-80gb"


def test_write_and_read_round_trip(tmp_path):
    path = S.write_json(
        tmp_path / "d" / "x.json", {**S.stamp("job", "Tesla V100", "Xeon", "n1"), "k": 1}
    )
    data = S.read_json(path)
    assert data["node_family"] == "v100" and data["k"] == 1 and data["node"] == "n1"


def test_read_json_refuses_a_file_without_a_family(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"k": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="no node_family"):
        S.read_json(bad)


def test_read_json_refuses_unparseable_text(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        S.read_json(bad)

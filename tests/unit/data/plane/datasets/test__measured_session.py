"""The one item of a session read from files."""

from __future__ import annotations

import json
import math

import pytest
import torch

from spectramr.data.index.real_sessions import sessions_from_manifest
from spectramr.data.plane.datasets._measured_session import measured_session_item
from spectramr.data.plane.datasets.real_sessions import RealSessionDataset
from tests.unit.data._real_sessions import sessions_config, write_people


def _item(sources):
    vectors = torch.ones(2, 12)
    item = measured_session_item(
        observed=torch.tensor([1.0, 4.0])[:, None, None].expand(2, 3, 3),
        reference=torch.full((2, 3, 3), 6.0),
        kspace=torch.full((2, 1, 3, 3), 12.0 + 0j),
        masks=torch.ones(2, 3, 3),
        maps=torch.ones(1, 3, 3),
        rows=[{}, {}],
        vectors=vectors,
        has_reference=True,
        subject="p",
        file_id="p-0",
        plane=1,
        sources=sources,
    )
    return item, vectors


def test_the_contrasts_share_one_scale_and_only_a_measured_one_has_a_free_gain() -> None:
    item, vectors = _item({"T1": {"TR_ms": "header"}})
    assert item["scale"] == 6.0 and item["observed_contrasts"][0, 0, 0] == pytest.approx(1 / 6)
    assert (item["reference_contrasts"] == 1).all() and (item["contrast_kspace"] == 2).all()
    assert item["acquisition_vector"][0, 10] == pytest.approx(1 / 6)
    assert (vectors == 1).all(), "the caller's table was scaled"
    assert item["free_contrast_gain"] and json.loads(item["value_sources"])["T1"]
    assert not {"free_contrast_gain", "value_sources"} & set(_item(None)[0])


def test_a_real_session_keeps_the_columns_it_had(tmp_path) -> None:
    """The settings written out by hand, bit for bit: a manifest's items do not change."""
    manifest = write_people(tmp_path)
    people = sessions_from_manifest(str(manifest), ["T1", "FLAIR"])
    item = RealSessionDataset(people, sessions_config(manifest))[0]
    want = torch.tensor(
        [
            [500 * 1e-3, 18.4 * 1e-3, 0.0, math.radians(90), 0.0, 7.5, 7.5, 5.0, 0.3,
             math.log10(0.3), 0.0, 1 / 100],
            [7500 * 1e-3, 98 * 1e-3, 1655 * 1e-3, math.radians(90), 0.0, 7.5, 7.5, 5.0, 0.3,
             math.log10(0.3), 0.0, 1 / 100],
        ],
        dtype=torch.float32,
    )  # fmt: skip
    vectors = item["acquisition_vector"].clone()
    vectors[:, 10] = 0
    assert torch.equal(vectors, want)
    assert item["acquisition_params"][1] == {
        "TR_ms": 7500.0, "TE_ms": 98.0, "FA_deg": 90.0, "b_s_per_mm2": 0.0, "TI_ms": 1655.0,
        "family": "inversion_recovery",
    }  # fmt: skip

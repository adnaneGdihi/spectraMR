"""``domain_mix`` on the plane ``UniversalMRIDataset`` (owner ruling 2026-12-09): a fastMRI list
mixing k-space files and image-only files is refused at construction under ``refuse`` (the
default) and served per file under ``per_file``; a one-domain list is unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.unit.data.plane.collation._same import bits
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.universal", exc_type=ImportError)


def _write(path: Path, kspace: bool) -> str:
    g = np.random.default_rng(len(path.name))
    with h5fx.File(path, "w") as f:
        if kspace:
            f["kspace"] = (g.standard_normal((2, 2, 6, 6)) + 1j).astype(np.complex64)
        else:
            f["reconstruction_rss"] = g.standard_normal((2, 6, 6)).astype(np.float32)
    return str(path)


@pytest.fixture
def lists(tmp_path):
    k = [_write(tmp_path / f"k{i}.h5", True) for i in range(2)]
    im = [_write(tmp_path / f"im{i}.h5", False) for i in range(2)]
    return {"mixed": [k[0], im[0], k[1]], "kspace": k, "image": im}


def _records(paths):
    return [{"primary_path": p, "slice_index": s} for p in paths for s in range(2)]


def test_a_mixed_list_is_refused_by_name_under_the_default(lists):
    k0, im0 = lists["mixed"][0], lists["mixed"][1]
    for kw in ({}, {"domain_mix": "refuse"}):
        with pytest.raises(ValueError, match="mixes domains") as info:
            plane_mod.UniversalMRIDataset(_records(lists["mixed"]), **kw)
        text = str(info.value)
        assert f"2 file(s) hold `kspace` (e.g. {k0})" in text
        assert f"1 hold only reconstruction_rss/_esc, served as images (e.g. {im0})" in text
        assert "data.domain.file_mix: per_file" in text


def test_a_mixed_list_is_served_per_file_when_declared(lists):
    ds = plane_mod.UniversalMRIDataset(_records(lists["mixed"]), domain_mix="per_file")
    assert len(ds) == 6
    assert ds[0]["input"].data.is_complex() and "image" not in ds[0]
    assert not ds[2]["input"].data.is_complex() and "image" in ds[2]


@pytest.mark.parametrize("kind", ["kspace", "image"])
def test_a_one_domain_list_is_unchanged(lists, kind):
    records = _records(lists[kind])
    refused = plane_mod.UniversalMRIDataset(records)
    served = plane_mod.UniversalMRIDataset(records, domain_mix="per_file")
    for i in range(len(refused)):
        a, b = refused[i]["input"].data, served[i]["input"].data
        assert a.dtype == b.dtype and bits(a).equal(bits(b))


def test_an_unknown_value_raises_in_rust_and_every_schema_value_parses(lists):
    from typing import get_args

    from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema

    with pytest.raises(ValueError, match="domain_mix \"both\": one of 'refuse', 'per_file'"):
        plane_mod.UniversalMRIDataset(_records(lists["kspace"]), domain_mix="both")
    for value in get_args(DataDomainConfigSchema.model_fields["file_mix"].annotation):
        plane_mod.UniversalMRIDataset(_records(lists["kspace"]), domain_mix=value)


def test_only_a_declared_mix_reaches_the_index_options():
    from spectramr.data.plane_spec.dataset_options import fastmri_options
    from spectramr.data.precision import active_precision

    def options(mix):
        return dict(
            fastmri_options(
                None,
                "none",
                maps=False,
                rss_volume_pairing="slice_interleave",
                precision=active_precision(),
                image_domain_crop_or_pad=None,
                inert={
                    "normalize_kspace": False,
                    "kspace_percentile": 0.99,
                    "log_scaling": False,
                    "num_virtual_coils": 4,
                },
                domain_mix=mix,
            )[1]
        )

    assert "domain_mix" not in options("refuse")
    assert options("per_file")["domain_mix"] == "per_file"

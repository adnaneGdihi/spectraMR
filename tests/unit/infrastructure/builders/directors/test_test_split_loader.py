"""The test loader serves the test manifest's files, not the training or validation ones."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.infrastructure.builders.directors.test_split import build_test_loader
from tests.utils import h5_fixture as h5fx
from tests.utils.manifest_v1 import build_m4raw_manifest

H, W = 32, 40
GROUPS = {"train": "2022000001", "val": "2022000002", "test": "2022000003"}


def _write_h5(path: Path) -> None:
    from tests.fixtures.self_supervised_batches import phantom_kspace

    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=phantom_kspace(H, W, 4, seed=1)[None])


def _manifest(root: Path, session: str) -> str:
    """The crate's v1 manifest of one M4Raw session of three T1 repetitions."""
    files = [("train", session, "T1", rep) for rep in (1, 2, 3)]
    return str(build_m4raw_manifest(root / session, files, writer=_write_h5))


@pytest.fixture()
def arm(tmp_path):
    from tests.fixtures.self_supervised_batches import load_arm, with_shape, without_shift_store

    config = without_shift_store(with_shape(load_arm("ei_multicoil_m4raw_r4"), (H, W)))
    manifests = {split: _manifest(tmp_path, session) for split, session in GROUPS.items()}
    source = config.data.source.model_copy(
        update={
            "root": str(tmp_path),
            "index_path": manifests["train"],
            "validation_index_path": manifests["val"],
            "test_index_path": manifests["test"],
        }
    )
    data = config.data.model_copy(
        update={
            "source": source,
            "coil_maps_root": None,
            "coil_maps_missing": "estimate",
        }
    )
    return config.model_copy(update={"data": data})


def test_the_test_loader_reads_the_test_files_only(arm):
    loader = build_test_loader(arm, num_workers=0, persistent_workers=False)
    names = {Path(p).name for rec in loader.dataset.index for p in rec["paths"]}
    assert names and all(n.startswith(GROUPS["test"]) for n in names), names

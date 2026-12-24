"""Site rows, written to a crate-built manifest v1, and drivers for the two site partitions.

``ManifestLoader.split_records`` splits a self-indexed route's own records; ``ManifestLoader.load_index``
splits a manifest pool (its narrowed route: a site leave-one-out). Both must resolve a record's site
identically (``test_site_split.py``), so both are fed the records the crate reads back.
"""

from __future__ import annotations

from pathlib import Path

from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.manifest_v1 import WHOLE, load_v1, write_v1
from tests.utils.data_config_stub import DataConfigStub

#: One row per disagreement shape; the file name is what a ``site_file_name_pattern`` reads.
ROWS: list[dict] = [
    # (a) the site column says hosp_a, the file name says hosp_b.
    {"path": "hosp_b_sub01.h5", "subject_id": "sub01", "site": "hosp_a"},
    # (b) no site column (manifest v1 has no vendor column; a vendor was never a site).
    {"path": "sub02.h5", "subject_id": "sub02"},
    # (c) site_10 contains the substring site_1.
    {"path": "sub03.h5", "subject_id": "sub03", "site": "site_10"},
    # (d) no site column: only the file name names the site.
    {"path": "hosp_a_sub04.h5", "subject_id": "sub04"},
    # (e) a plain record at another site, so neither split is ever empty.
    {"path": "sub05.h5", "subject_id": "sub05", "site": "hosp_c"},
    # (f) no site column and no site in the file name.
    {"path": "sub06.h5", "subject_id": "sub06"},
]


def write_manifest(root: Path, rows: list[dict] = ROWS) -> Path:
    """The crate's v1 manifest of ``rows`` (empty files under ``root``)."""
    root.mkdir(parents=True, exist_ok=True)
    for r in rows:
        (root / r["path"]).touch()
    full = [{"contrast": "T1", **r} for r in rows]
    return write_v1("manifest_from_files", root, "brain_fastmri", full, root / "sites.json")


def names(records: list[dict]) -> set[str]:
    return {r["relative_path"] for r in records}


def site_cfg(holdout, pattern=None, manifest: Path | None = None):
    cfg = DataConfigStub(
        dataset_type="kspace",
        index_path=None if manifest is None else str(manifest),
        validation_index_path=None,
        holdout_site=holdout,
        validation_split=0.2,
    )
    cfg.split = cfg.split.model_copy(update={"site_file_name_pattern": pattern})
    return cfg


def manifest_loader_split(holdout, manifest: Path, pattern=None) -> tuple[set[str], set[str]]:
    """Drive ``ManifestLoader.split_records`` (the self-indexed routes) on the manifest's records."""
    records = load_v1(manifest, knob="test", strategy=WHOLE, seed=0, naming="release").records
    train, val = ManifestLoader.split_records(records, site_cfg(holdout, pattern), 0)
    return names(train), names(val)


def pool_split(holdout, manifest: Path, pattern=None) -> tuple[set[str], set[str]]:
    """Drive ``ManifestLoader.load_index`` (the manifest pool route) on the manifest."""
    out = ManifestLoader.load_index(site_cfg(holdout, pattern, manifest), 0)
    return names(out.train), names(out.val)

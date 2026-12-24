"""Runtime messages never point a user at a script that was removed."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REMOVED = (
    "scripts/preprocessing/generate_paired_manifest.py",
    "scripts/preprocessing/inspect_bart.py",
    "scripts/preprocessing/dicom_to_nifti.py",
    "scripts/data/show_mrixfields_dimensions.py",
    "scripts/diagnose_nan_files.py",
)
ROOTS = (
    "src/spectramr/config",
    "src/spectramr/data/index",
    "src/spectramr/data/plane",
    "src/spectramr/infrastructure",
    "scripts/data/gen_external_dataset_manifests.py",
    "scripts/data/extract_external_datasets.py",
)


def test_no_message_names_a_removed_script() -> None:
    hits = []
    for root in ROOTS:
        base = REPO / root
        for path in [base] if base.is_file() else sorted(base.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            hits += [f"{path.relative_to(REPO)}: {name}" for name in REMOVED if name in text]
    assert not hits, hits

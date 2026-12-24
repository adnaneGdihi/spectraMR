"""The quantitative-map index: BIDS tree or manifest, one record per subject."""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["build_quantitative_index", "load_quantitative_manifest"]


def load_quantitative_manifest(
    manifest_path: str | Path, target_maps: list[str]
) -> list[dict[str, Any]]:
    """Load a pre-built quantitative index from a committed-generator manifest.

    Non-BIDS quantitative corpora (e.g. the cluster NIST-MRF in-vivo parameter
    maps under ``Subj_*/MRF_7SLICE_5MM_<TYPE>_MAP_MASKED_*/MRF_<TYPE>.nii.gz``)
    are indexed by a deterministic generator
    (``scripts/data/build_nist_mrf_manifest.py``) rather than the BIDS globber,
    so the layout-specific scanning stays a committed SSOT producer and this
    loader only consumes its records. The manifest is a JSON list of records in
    the :class:`QuantitativeMapDataset` contract; we validate that every record
    carries non-empty ``input_paths`` and all requested ``target_maps`` so a
    silently-incomplete manifest fails loud (CLAUDE.md #9) rather than yielding
    half subjects.
    """
    import json

    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Quantitative manifest not found: {manifest_path}. Generate it on "
            f"the cluster with scripts/data/build_nist_mrf_manifest.py."
        )
    records = json.loads(path.read_text())
    if not isinstance(records, list):
        raise ValueError(
            f"Quantitative manifest {manifest_path} must be a JSON list of "
            f"records, got {type(records).__name__}."
        )
    want = [m.lower() for m in target_maps]
    for i, rec in enumerate(records):
        if not rec.get("input_paths"):
            raise ValueError(
                f"Quantitative manifest record {i} ({rec.get('subject_id')!r}) "
                f"has empty 'input_paths'."
            )
        have = {k.lower() for k in (rec.get("map_paths") or {})}
        missing = [m for m in want if m not in have]
        if missing:
            raise ValueError(
                f"Quantitative manifest record {i} ({rec.get('subject_id')!r}) "
                f"is missing requested map(s) {missing}; has {sorted(have)}."
            )
    return records


def build_quantitative_index(
    data_root: str | Path,
    target_maps: list[str],
    input_contrast_suffixes: list[str] | None = None,
    map_suffixes: dict[str, str] | None = None,
    manifest_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Glob a BIDS-ish directory tree into a quantitative index.

    Looks for ``sub-*/anat/sub-*_{contrast}.nii.gz`` under ``data_root``.
    The default suffix mapping follows BIDS conventions:

    - Inputs: ``T1w``, ``T2w``, ``PDw`` (override via ``input_contrast_suffixes``)
    - Maps: ``T1map``, ``T2map``, ``T2starmap``, ``PDmap``, ``ADCmap``

    Args:
        data_root: Top-level directory containing ``sub-*`` subdirectories.
        target_maps: Names of maps to look for (e.g., ``['t1', 't2', 'pd']``).
        input_contrast_suffixes: BIDS contrast suffixes to glob as inputs.
        map_suffixes: Map name → BIDS-suffix override (e.g.,
            ``{'t1': 'T1map', 't2star': 'T2starmap'}``).
        manifest_path: If given, bypass the BIDS globber and load records from a
            committed-generator manifest (non-BIDS corpora — e.g. NIST-MRF).

    Returns:
        A list of records compatible with :class:`QuantitativeMapDataset`.
    """
    if manifest_path:
        return load_quantitative_manifest(manifest_path, target_maps)

    root = Path(data_root)
    input_contrast_suffixes = input_contrast_suffixes or ["T1w", "T2w"]
    default_map_suffixes = {
        "t1": "T1map",
        "t2": "T2map",
        "t2star": "T2starmap",
        "pd": "PDmap",
        "adc": "ADCmap",
        "fa_dti": "FAmap",
    }
    if map_suffixes:
        default_map_suffixes.update(map_suffixes)

    records: list[dict[str, Any]] = []
    for subj_dir in sorted(root.glob("sub-*")):
        if not subj_dir.is_dir():
            continue
        anat_dir = subj_dir / "anat"
        if not anat_dir.exists():
            anat_dir = subj_dir  # Flat layout fallback.
        subject_id = subj_dir.name

        # Find input contrasts.
        input_paths: list[str] = []
        for suffix in input_contrast_suffixes:
            matches = sorted(anat_dir.glob(f"{subject_id}*_{suffix}.nii*"))
            if matches:
                input_paths.append(str(matches[0]))

        # Find requested maps.
        map_paths: dict[str, str] = {}
        for map_name in target_maps:
            suffix = default_map_suffixes.get(map_name, map_name)
            matches = sorted(anat_dir.glob(f"{subject_id}*_{suffix}.nii*"))
            if matches:
                map_paths[map_name] = str(matches[0])

        # Only include records with at least one input AND all requested maps.
        if input_paths and len(map_paths) == len(target_maps):
            records.append(
                {
                    "subject_id": subject_id,
                    "file_id": subject_id,
                    "input_paths": input_paths,
                    "map_paths": map_paths,
                }
            )

    return records

"""Scans of the external low-field datasets, found by the file names their records publish.

The names of ``leiden_47mt`` (Zenodo 24984602) and ``nist_diffusion_64mt`` (NIST mds2-3896) come from
the public file listings and were not tried on the real files; those of ``osi2one_47mt_recon`` (Zenodo
19661402) were. ``pattern`` replaces a published name when a release changes it. A person is
``subject``: split by it, never by scan, session or group of scans.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.readers import RawRecord, Selector, read
from spectramr.data.readers.headers import hdf5_walk

__all__ = [
    "EXTERNAL_SCANS",
    "SHARED_PEOPLE",
    "ExternalScan",
    "FileKind",
    "dataset_folder",
    "find_scans",
    "read_scan",
]


@dataclass(frozen=True)
class FileKind:
    """``pattern``: a path below the dataset's folder; ``{subject}``, ``{session}`` and
    ``{contrast}`` each match one piece of a name, and the same text where they are repeated."""

    field_t: float | None
    pattern: str


@dataclass(frozen=True)
class ExternalScan:
    """One file. ``contrast`` is the file name's own word for it, not a checked weighting."""

    dataset: str
    kind: str
    field_t: float | None
    subject: str
    session: str | None
    contrast: str
    path: Path

    def row(self) -> dict[str, Any]:
        """As the ``scans.json`` of ``build_field_pairs.py`` wants it, without the ``pose``."""
        return asdict(self) | {"path": str(self.path), "person": self.subject}


_LEIDEN = "repeatability_share_data"
_DOUBLE = "Undersampling_double_sessions"

#: Datasets that hold the same people, by subject number, session names and file names: never train
#: on one and test on the other.
SHARED_PEOPLE: Mapping[str, str] = {
    "leiden_47mt": "osi2one_47mt_recon",
    "osi2one_47mt_recon": "leiden_47mt",
}

EXTERNAL_SCANS: Mapping[str, Mapping[str, FileKind]] = {
    "leiden_47mt": {
        "image_47mt": FileKind(
            0.047,
            f"{_LEIDEN}/sub-{{subject}}/ses-{{session}}/anat/"
            "sub-{subject}_ses-{session}_{contrast}.nii.gz",
        ),
        # The names here carry sequence and place in one word: T1w_TSE_Lab1.
        "kspace_47mt": FileKind(0.047, f"{_LEIDEN}/k-space_data/{{subject}}/{{contrast}}.h5"),
        "image_3t": FileKind(
            3.0, f"{_LEIDEN}/3T_Data_defaced/{{subject}}/anat/sub-{{subject}}_{{contrast}}.nii.gz"
        ),
        "undersampled_image_47mt": FileKind(
            0.047, f"{_DOUBLE}/sub-{{subject}}/anat/sub-{{subject}}_{{contrast}}.nii.gz"
        ),
        "undersampled_kspace_47mt": FileKind(
            0.047, f"{_DOUBLE}/ISMRMRD/{{subject}}/{{contrast}}.h5"
        ),
    },
    "osi2one_47mt_recon": {
        # With the noise correction, zeros stand for the lines that were not acquired.
        "kspace_47mt": FileKind(0.0466, "noise_corr_on/{subject}/{contrast}.h5"),
        "kspace_47mt_uncorrected": FileKind(0.0466, "noise_corr_off/{subject}/{contrast}.h5"),
        "image_47mt": FileKind(0.0466, "noise_corr_on/{subject}/{contrast}.dcm"),
    },
    "nist_diffusion_64mt": {
        "image_64mt": FileKind(0.064, "participant{subject}/{contrast}_64mT.hdf5"),
        "image_3t": FileKind(3.0, "participant{subject}/{contrast}_3T.hdf5"),
        "image_3t_high": FileKind(3.0, "participant{subject}/{contrast}_3T_high.hdf5"),
        "nifti_3t_high": FileKind(3.0, "participant{subject}/{contrast}_3T_high.nii"),
        "labels": FileKind(None, "participant{subject}/{contrast:segmentation}.hdf5"),
        "labels_high": FileKind(None, "participant{subject}/{contrast:segmentation}_high.hdf5"),
    },
}


def _kinds(dataset: str) -> Mapping[str, FileKind]:
    if dataset not in EXTERNAL_SCANS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(EXTERNAL_SCANS)}")
    return EXTERNAL_SCANS[dataset]


def dataset_folder(dataset: str, root: str | Path | None = None) -> Path:
    """``root``, or ``databases/external/<dataset>`` under the configured data root."""
    _kinds(dataset)
    tried = [str(root)] if root else [f"databases/external/{dataset}", f"external/{dataset}"]
    expected = []
    for name in tried:
        try:
            folder = Path(PathResolver.resolve(name))
        except FileNotFoundError:
            expected.append(PathResolver.resolve(name, must_exist=False))
            continue
        if folder.is_dir():
            return folder
        expected.append(str(folder))
    raise FileNotFoundError(
        f"dataset {dataset!r} is not on this machine: expected the folder {' or '.join(expected)}. "
        f"Pass root (--root on the command line), or set SPECTRAMR_DATA_ROOT to the folder that "
        f"holds external/{dataset}."
    )


def _regex(pattern: str) -> re.Pattern[str]:
    """``{name}`` as a group, ``{name:word}`` as a group of that one word, a repeat as its text."""
    seen: set[str] = set()
    out = []
    for text, name, word in re.findall(r"([^{}]*)(?:\{(\w+)(?::(\w+))?\})?", pattern):
        out.append(re.escape(text))
        if not name:
            continue
        if name not in ("subject", "session", "contrast"):
            raise ValueError(f"pattern {pattern!r}: unknown field {{{name}}}")
        out.append(f"(?P={name})" if name in seen else f"(?P<{name}>{word or '[^/]+?'})")
        seen.add(name)
    if missing := {"subject", "contrast"} - seen:
        raise ValueError(f"pattern {pattern!r} has no {{{'}, {'.join(sorted(missing))}}}")
    # An archive may be unpacked below folders of its own.
    return re.compile("(?:.*/)?" + "".join(out))


def find_scans(
    dataset: str, kind: str, *, root: str | Path | None = None, pattern: str | None = None
) -> list[ExternalScan]:
    """The files of ``kind``, sorted by path; raises when the folder or every file is missing."""
    kinds = _kinds(dataset)
    if kind not in kinds:
        raise ValueError(f"{dataset} has no kind {kind!r}; known: {sorted(kinds)}")
    folder, used = dataset_folder(dataset, root), pattern or kinds[kind].pattern
    match = _regex(used)
    scans = []
    for path in sorted(folder.rglob("*" + Path(used).suffix)):
        if (found := match.fullmatch(path.relative_to(folder).as_posix())) is None:
            continue
        name = found.groupdict()
        scans.append(ExternalScan(
            dataset, kind, kinds[kind].field_t, name["subject"], name.get("session"),
            name["contrast"], path,
        ))  # fmt: skip
    if not scans:
        raise FileNotFoundError(
            f"dataset {dataset!r}: no {kind} file matches {used!r} below {folder}. Unpack the "
            "archives there, or pass pattern (--pattern) if this release names its files otherwise."
        )
    return scans


def read_scan(scan: ExternalScan, *, key: str | None = None) -> RawRecord:
    """The file's array and attributes. The arrays inside the NIST HDF5 files are not documented
    in their record, so ``key`` is required there."""
    if scan.path.suffix != ".hdf5":
        return read(scan.path)
    names = [name for name, kind, _, _ in hdf5_walk(scan.path)[0] if kind == "dataset"]
    if key not in names:
        raise ValueError(f"{scan.path}: name the array with key; got {key!r}, the file has {names}")
    return read(scan.path, Selector(key=key))

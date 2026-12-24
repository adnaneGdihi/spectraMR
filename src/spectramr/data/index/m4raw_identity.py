"""Who a M4Raw file belongs to, parsed once.

M4Raw ships ``<patient>_<contrast><NN>.h5``. Three different questions are
answered by three different slices of that name, and conflating them is the
mistake this module exists to stop:

``subject``
    The patient. The **independence** unit: two contrasts of one patient share
    an anatomy, so counting them as separate draws inflates ``n`` in a
    Hoeffding bound (#1707).

``repetition_group``
    ``(patient, contrast)`` -- the set of repeated acquisitions the NEX target
    averages. This is what ``M4RawRepetitionDataset`` groups on, and it is NOT
    an independence unit.

``repetition``
    Which acquisition of that group. Repetitions are **exchangeable by
    construction**: the same anatomy measured again, differing only in an
    independent noise draw.

The grouping rule used to be written twice -- ``stem[:-2]`` inside the dataset
and ``file_id[:-2]`` in the manifest generator -- so this is the one owner both
now call. A third copy was about to be added for the batch identity fields,
which is what prompted electing one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

__all__ = [
    "M4RAW_CONTRASTS",
    "M4RAW_REPETITIONS_BY_CONTRAST",
    "NEX_AVERAGE_REPETITION",
    "M4RawIdentity",
    "group_by_repetition",
    "m4raw_patient",
    "m4raw_release_patient",
    "order_repetitions",
    "parse_m4raw_file_id",
    "path_group_key",
    "repetition_group_key",
]

#: The trailing repetition counter, e.g. ``01`` in ``2022061001_T101``.
_REPETITION_DIGITS = 2

#: The counter of a group's NEX average (``nex_averaging``). M4Raw numbers its own
#: acquisitions from ``01``, so ``00`` names a derived file and cannot shadow one.
NEX_AVERAGE_REPETITION = "00"

#: Contrast -> the number of repetitions M4Raw ships (#1172); the declared expectation
#: ``spectramr audit`` checks ``model_kwargs.num_repetitions`` against (#1173).
#:
#: Not ``m4raw_dataset.CONTRAST_MAP``, whose values are class indices: ``"FLAIR": 2`` agrees
#: there by coincidence alone. PD is absent rather than guessed, because its count varies;
#: a consumer reads a missing key as "cannot validate", never as zero (non-negotiable 3).
M4RAW_REPETITIONS_BY_CONTRAST: dict[str, int] = {
    "T1": 3,
    "T2": 3,
    "FLAIR": 2,
}

#: Contrasts the M4Raw release ships; a pairing naming anything else is a typo.
M4RAW_CONTRASTS: frozenset[str] = frozenset(M4RAW_REPETITIONS_BY_CONTRAST)

#: A stem named exactly as the release names its files: ten-digit patient, contrast, two-digit
#: counter. Matched whole because :func:`parse_m4raw_file_id` also "parses" fastMRI and BIDS
#: names (``file_brain_AXT1_201_6002717``, ``sub-0001_ses-01``); GRE files are named alike.
_RELEASE_STEM = re.compile(rf"(\d{{10}})_(?:{'|'.join(sorted(M4RAW_CONTRASTS | {'GRE'}))})\d{{2}}")


class M4RawIdentity(NamedTuple):
    """The three identities latent in one M4Raw file name."""

    subject: str
    contrast: str
    repetition: str
    repetition_group: str


def repetition_group_key(file_id: str) -> str:
    """The NEX group a file belongs to: ``(patient, contrast)``.

    Short names cannot carry a two-digit suffix, so they are their own group
    rather than being truncated into a shared one.
    """
    if len(file_id) < _REPETITION_DIGITS + 1:
        return file_id
    return file_id[:-_REPETITION_DIGITS]


def path_group_key(path: Path) -> str:
    """:func:`repetition_group_key` of an acquisition file, extensions of any depth ignored."""
    return repetition_group_key(path.name.split(".")[0])


def order_repetitions[P: (str, Path)](paths: Iterable[P]) -> list[P]:
    """The repetitions of a group in file-name order (``T101``, ``T102``, ``T103``).

    The name decides, never the directory: node-local staging puts each copy under its own
    ``@<mtime_ns>-<size>/`` parent, so a full-path sort orders a staged group by file size.
    """
    return sorted(paths, key=lambda p: (Path(p).name, str(p)))


def group_by_repetition(files: Iterable[Path]) -> list[list[Path]]:
    """Bucket acquisition files by :func:`repetition_group_key`; each group in
    :func:`order_repetitions` order, singletons kept.

    The one place that turns a flat file list into NEX groups; callers that need
    multi-repetition groups only filter the result.
    """
    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(path_group_key(f), []).append(f)
    return [order_repetitions(paths) for paths in groups.values()]


def parse_m4raw_file_id(file_id: str) -> M4RawIdentity:
    """Decompose ``<patient>_<contrast><NN>`` without assuming it parses.

    A name that does not carry the convention degrades to ``subject == file_id``
    with an empty contrast and repetition. That is deliberate: the identity is
    used to GROUP, and putting an unparsed file in a group of its own is
    correct, whereas guessing a subject would silently merge two patients.

    Examples:
        >>> parse_m4raw_file_id("2022061001_T101")
        M4RawIdentity(subject='2022061001', contrast='T1', repetition='01', ...)
        >>> parse_m4raw_file_id("2022061001_FLAIR02").contrast
        'FLAIR'
    """
    group = repetition_group_key(file_id)
    repetition = file_id[-_REPETITION_DIGITS:] if group != file_id else ""
    if not repetition.isdigit():
        # Not the convention: one group of its own, no contrast claimed.
        return M4RawIdentity(subject=file_id, contrast="", repetition="", repetition_group=file_id)
    subject, _, contrast = group.rpartition("_")
    if not subject:
        # No separator, so the whole stem names the subject and no contrast is
        # claimed -- reading the leading characters as one would be a guess.
        return M4RawIdentity(
            subject=group, contrast="", repetition=repetition, repetition_group=group
        )
    return M4RawIdentity(
        subject=subject, contrast=contrast, repetition=repetition, repetition_group=group
    )


def m4raw_patient(file_id: str) -> str:
    """The patient of a file that must follow the convention; raises naming it otherwise.

    The split keys on this. The degrading parse would make an unparsed file its own patient
    and so let the rest of that patient's files land on the other side.
    """
    ident = parse_m4raw_file_id(file_id)
    if not ident.contrast or not ident.repetition:
        raise ValueError(
            f"M4Raw file {file_id!r} is not named '<patient>_<contrast><NN>' (e.g. "
            "2022061003_T101), so its patient is unknown and the train/validation split "
            "cannot keep that patient on one side. Rename or drop the file."
        )
    return ident.subject


def m4raw_release_patient(file_id: str) -> str | None:
    """The patient of a stem named exactly as the M4Raw release names files, else ``None``.

    For indexes whose dataset type declares no naming rule and may hold any dataset, so a
    name that is not an M4Raw name is never read as one.
    """
    match = _RELEASE_STEM.fullmatch(file_id)
    return match.group(1) if match else None


def check_store_file_id(file_id: str) -> str:
    """``file_id`` itself when it carries the M4Raw ``<patient>_<contrast><NN>`` convention.

    The store is keyed by repetition group, the id without its two-digit suffix. Any
    other id would be cut by the same rule (``file1000001`` -> ``file10000``) and could
    read another scan's maps, so it is refused.
    """
    from spectramr.data.index.m4raw_identity import parse_m4raw_file_id

    identity = parse_m4raw_file_id(file_id)
    # M4Raw subjects are numeric and contrasts are named (T1, T2, FLAIR); a fastMRI id
    # such as file_brain_AXT2_200_2001234 also ends in two digits and must not parse.
    if not (identity.subject.isdigit() and identity.contrast[:1].isalpha() and identity.repetition):
        raise ValueError(
            f"data.coils.keep_measurement: file_id {file_id!r} is not an M4Raw "
            "<patient>_<contrast><NN> id, so the repetition-group store has no key for it."
        )
    return file_id


def _maps_origin(source: Any, file_id: str) -> tuple[str, str]:
    """``(repetitions the maps were estimated from, whether this record is one of them)``.

    Read from the file's ``meta``; a file written before ``source_files`` was recorded
    says ``unrecorded`` rather than guessing.
    """
    from spectramr.data.m4raw.coil_maps import map_path, read_map_meta

    meta = read_map_meta(map_path(source.root, file_id))
    files = [str(name).rsplit(".", 1)[0] for name in meta.get("source_files") or ()]
    if not files:
        return "unrecorded", "unrecorded"
    # input_repetition estimates from the group's first sorted repetition alone.
    used = files[:1] if meta.get("recipe") == "input_repetition" else files
    return ",".join(used), "yes" if file_id in used else "no"

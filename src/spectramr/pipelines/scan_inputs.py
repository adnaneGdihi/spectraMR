"""Scanner files among the inputs of ``spectramr infer``, served by the arm's own loader.

DICOM is read where it lies. Images of other scanners become NIfTI volumes and raw k-space becomes
``.h5`` k-space, once, under ``<output>/imported_inputs``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.affine_ops import canonical_shape
from spectramr.data.index.inference_manifest import contrast_of, source_affine
from spectramr.data.live_exchange import SESSION_SUBJECT
from spectramr.data.plane.writers.dicom_series import announce_identity, refuse_unwritable
from spectramr.data.readers.dicom_volumes import DicomSource, dicom_sources
from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.readers.records import Place
from spectramr.data.readers.volume_geometry import volume_places
from spectramr.data.scan_import.convert import (
    DICOM,
    ImportedVolume,
    ImportOptions,
    import_scan,
    is_kspace,
    scan_reader,
    unique_stems,
    volume_names,
)
from spectramr.data.scan_import.identity import numbered_volumes
from spectramr.data.scan_import.images import chosen
from spectramr.data.scan_import.settings import declared_contrast, import_options
from spectramr.pipelines.scan_routes import PLACED, input_kind, steps_off_the_scan, turns_inputs

FOLDER = "imported_inputs"
#: A file or folder, and the volume of it where it is DICOM the loader reads.
Input = tuple[Path, str | None]


@dataclass(frozen=True)
class ScanInputs:
    """What to serve, in input order, and which scan each came from."""

    inputs: list[Input]
    #: The dataset type whose loader reads them.
    dataset_type: str
    places: Mapping[Input, Place]
    imported: Mapping[Input, ImportedVolume] = field(default_factory=dict)
    dicom: Mapping[Input, DicomSource] = field(default_factory=dict)
    #: Output name of each DICOM volume, where its own may not be written.
    names: Mapping[Input, str] = field(default_factory=dict)
    #: The arm serves RAS+ volumes, whatever the axis order of the input.
    turned: bool = False

    @property
    def paths(self) -> list[Path]:
        return [path for path, _ in self.inputs]

    @property
    def volumes(self) -> list[str | None]:
        return [volume for _, volume in self.inputs]

    def name(self, item: Input, own: str) -> str:
        return self.names[item] if self.names else own

    def affine(self, item: Input) -> np.ndarray | None:
        """The affine an output of ``item`` carries, or None where the input has none."""
        place = self.places.get(item)
        return source_affine(item[0]) if place is None else place[1]

    def stamp(self) -> list[dict[str, str]]:
        """One row per scanner volume; a source whose name may not be written is given by number."""
        if self.names:
            return [
                {"name": name, "reader": DICOM, "volume": str(volume)}
                for (_, volume), name in self.names.items()
            ]
        in_place = [ImportedVolume(p, p, DICOM, str(v)) for p, v in self.dicom]
        return [v.stamp() for v in (*self.imported.values(), *in_place)]


def _same_contrast(config: Any) -> bool:
    """False for an arm that makes one contrast from another: the input's TE and TR are not its own."""
    given, made = (getattr(config.data, f"{s}_contrast", None) for s in ("input", "target"))
    return given is None or made is None or given.name == made.name


def _dicom_volumes(config: Any, path: Path, options: ImportOptions) -> dict[Input, DicomSource]:
    """The chosen volumes of the DICOM file or folder ``path``, which stay there."""
    found = dicom_sources(path)
    names = chosen(list(found), options.volumes, path)
    sources: dict[Input, DicomSource] = {(path, n): s for n in names if (s := found[n]) is not None}
    if lost := [n for n in names if found[n] is None]:
        raise ValueError(f"{path}: volume {', '.join(lost)} has no place in space")
    if _same_contrast(config):
        return sources
    return {k: replace(s, acquisition={}) for k, s in sources.items()}


def import_scan_inputs(config: Any, inputs: Sequence[str | Path], directory: Path) -> ScanInputs:
    """The volumes of ``inputs``; vendor images and raw k-space are converted into ``directory``.

    Raises:
        ValueError: the arm does not read what a scan holds (images or k-space) or the direction its
            format has, its output format cannot hold the scan, or the scan needs a
            ``data.scan_import`` setting not given.
        NotImplementedError: the library does not read a scan's variant; its message names it.
    """
    readers = {Path(p).resolve(): scan_reader(p) for p in inputs}
    kind = input_kind(config, readers)
    converted = [p for p, reader in readers.items() if reader not in (None, DICOM)]
    stems = unique_stems(converted) if converted else {}
    subjects = count(int(SESSION_SUBJECT))
    served: list[Input] = []
    imported: dict[Input, ImportedVolume] = {}
    dicom: dict[Input, DicomSource] = {}
    for path, reader in readers.items():
        if reader is None:
            served.append((path, None))
            continue
        kspace = is_kspace(reader)
        options = import_options(config, kspace=kspace)
        if reader == DICOM:
            found = _dicom_volumes(config, path, options)
            served += found
            dicom |= found
            continue
        name_of: Callable[[str], str] = volume_names(stems[path], options)
        if kspace:
            contrast = declared_contrast(config) or contrast_of(path, config.data.pairing.contrasts)
            name_of = volume_names(stems[path], options, f"_{contrast}")
            if config.data.dataset_type == "m4raw":  # whose loader reads the subject off the name
                name_of = lambda _, c=contrast: f"{next(subjects)}_{c}01"  # noqa: E731
        for volume in import_scan(path, directory, name_of, options):
            served.append((volume.path.resolve(), None))
            imported[served[-1]] = volume
    places = volume_places((str(p), v) for p, v in served if (p, v) not in dicom)
    scans = ScanInputs(
        served,
        kind,
        {(Path(p), v): place for (p, v), place in places.items() if place is not None}
        | {item: (source.shape, source.affine) for item, source in dicom.items()},
        imported,
        dicom,
        turned=turns_inputs(config),
    )
    output = config.data.modes.infer.output
    if output is not None and output.format in PLACED and (moved := steps_off_the_scan(config)):
        raise ValueError(
            f"{moved} leaves the images on another grid than the scan, where a {output.format} output "
            "would not lie: write h5 or npy, or drop the step for inference."
        )
    if dicom and (output is None or output.dicom_identity == "none"):
        scans = replace(scans, names=numbered_volumes(served))
    return scans if output is None or output.format != "dicom" else _writable(scans, output)


def refuse_other_grid(
    scans: ScanInputs, item: Input, plane: Sequence[int], output_format: str
) -> None:
    """Raise where the loader changed the ``(H, W)`` of an image input and the output states a place.

    A volume smaller than ``data.sampling.patch_size`` is padded, and ``data.crop_or_pad`` and
    ``data.resample`` change it too; the affine of the input would then put the prediction elsewhere.
    """
    if output_format not in PLACED or (place := scans.places.get(item)) is None:
        return
    shape, affine = place
    size = (*shape, 1)[:3]
    given = tuple((canonical_shape(size, affine)[0] if scans.turned else size)[:2])
    if given != tuple(plane):
        raise ValueError(
            f"{item[0]}: its slices are {given} and the loader serves {tuple(plane)}, so a "
            f"{output_format} output would not lie where the input does. Set data.sampling.patch_size "
            "no larger than the slices and turn data.crop_or_pad and data.resample off for inference, "
            "or write h5 or npy."
        )


def _writable(scans: ScanInputs, output: Any) -> ScanInputs:
    """``scans`` once each input is seen to fit a DICOM output, before the model runs."""
    if output.dicom_identity == "source":
        if other := [str(i[0]) for i in scans.inputs if i not in scans.dicom]:
            raise ValueError(
                f"output.dicom_identity: source needs DICOM inputs, and {other} are not"
            )
        announce_identity(len(scans.dicom))
    placed = {item: scans.affine(item) for item in scans.inputs}
    affines = {item: affine for item, affine in placed.items() if affine is not None}
    if absent := [str(path) for path, volume in placed if (path, volume) not in affines]:
        raise ValueError(f"{absent}: DICOM output needs the source affine, and they have none")

    def trial(item: Input) -> None:
        refuse_unwritable(affines[item], scans.dicom.get(item), output.dicom_identity)

    map_headers(trial, scans.inputs)
    return scans


__all__ = ["FOLDER", "Input", "ScanInputs", "import_scan_inputs", "refuse_other_grid"]

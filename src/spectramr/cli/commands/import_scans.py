"""``spectramr import-scans``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def import_scans(args: argparse.Namespace) -> int:
    """Convert vendor image or raw scanner files into a training set."""
    from spectramr.config.schemas.data.scan_import import ScanImportConfigSchema
    from spectramr.data.scan_import.convert import ImportOptions
    from spectramr.pipelines.import_scans import import_scans as run

    # The block's own validation, so a flag and data.scan_import accept the same values.
    volumes = args.volumes if args.volumes not in (["single"], ["all"]) else args.volumes[0]
    block = ScanImportConfigSchema(volumes=volumes)
    result = run(
        args.inputs,
        args.output,
        ImportOptions(
            volumes=block.volumes,
            readout_axis=args.readout_axis,
            readout_oversampling=args.readout_oversampling,
            line_order=args.line_order,
        ),
        contrast=args.contrast,
        subjects=args.subjects,
    )
    print(f"{len(result.files)} volume(s) of {len(result.subjects)} subject(s) in {args.output}")
    if result.key is None:
        print("The folder names are written into the outputs; --subjects numbered keeps them out.")
    else:
        print(f"Which folder each subject number stands for: {result.key} (keep it apart)")
    print(f"data.dataset_type: {result.dataset_type}")
    print(f"data.source.index_path: {result.manifest}")
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "import-scans",
        help="Convert Bruker, Philips, GE, TWIX or ISMRMRD scans into a training set",
        description=(
            "Images (Bruker 2dseq, Philips PAR/REC) become NIfTI volumes; Cartesian raw "
            "k-space (Bruker, Philips list/data, GE P-file, Siemens TWIX, ISMRMRD) becomes HDF5. "
            "A manifest beside them lists every volume with its subject."
        ),
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Scans, or folders that hold them")
    parser.add_argument("--output", "-o", required=True, type=Path, help="A new folder")
    parser.add_argument(
        "--volumes",
        nargs="+",
        default=["single"],
        help="'single' (default; refuses a scan of several), 'all', or names and shell patterns",
    )
    parser.add_argument("--contrast", default=None, help="Contrast of the scans; raw files need it")
    parser.add_argument(
        "--subjects",
        choices=["folder", "numbered"],
        default="folder",
        help="The scans of one parent folder are one subject. 'folder' (default) writes the folder "
        "names, which may name people, into the file names, records and manifest; 'numbered' writes "
        "sub-0001, sub-0002, ... and the names into <output>_subject_key.json beside the output",
    )
    parser.add_argument("--readout-axis", choices=["first", "last"], default=None)
    parser.add_argument("--readout-oversampling", choices=["remove", "keep"], default=None)
    parser.add_argument(
        "--line-order",
        choices=["declared", "acquisition"],
        default="declared",
        help="'acquisition' accepts a raw file that does not say which phase encoding each line "
        "holds, taking its lines as a linear order",
    )
    parser.set_defaults(func=import_scans)


__all__ = ["attach_subparsers", "import_scans"]

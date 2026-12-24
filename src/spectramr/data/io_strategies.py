"""IO Strategies for Universal MRI Data Loading.

This module abstracts file format details (H5 vs. NIfTI vs. DICOM)
from the dataset class. Normalizes everything into a standard format:
{'data': Tensor, 'kspace': Optional[Tensor], 'affine': Optional[Matrix]}

{'data': Tensor, 'kspace': Optional[Tensor], 'affine': Optional[Matrix]}

.. mermaid::

    classDiagram
        class IOStrategy {
            <<interface>>
            +load(path) -> dict
        }
        class FastMRIH5Strategy {
            +load(h5_path)
        }
        class NiftiStrategy {
            +load(nii_path)
        }
        class DicomStrategy {
            +load(dcm_path)
        }
        class IOStrategyFactory {
            +create(name)
            +register(name, wrapper)
        }

        IOStrategy <|-- FastMRIH5Strategy
        IOStrategy <|-- NiftiStrategy
        IOStrategy <|-- DicomStrategy
        IOStrategyFactory ..> IOStrategy : creates
"""

import functools
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.io_native_routes import (
    ITK_VOLUME_SUFFIXES,
    ItkVolumeStrategy,
    load_dicom_native,
    load_twix_native,
)
from spectramr.data.ismrmrd_header import header_text, read_ismrmrd_header
from spectramr.data.precision import active_precision
from spectramr.data.readers.registry import RawRecord, slice_index_tuple

logger = logging.getLogger(__name__)


def _hold_complex(arr: np.ndarray) -> np.ndarray:
    """Hold a complex k-space read in the run's precision (complex64 unless ``data.precision`` says otherwise)."""
    if arr.dtype.kind == "c":
        return active_precision().cast_array(arr)
    return arr


def read_h5_dataset_native(path: Path, key: str, slice_index: int | None = None) -> RawRecord:
    """One named HDF5 dataset (or one slice of it) from the native hdf5 reader (native backend only).

    The format is known here, so the read goes to that reader directly: ``read()`` would first
    open the file with h5py to test whether it is an ISMRMRD container, and a file with a
    ``{key}`` dataset is not one (that needs ``data`` and ``xml`` groups). A missing dataset
    raises ``KeyError`` and a slice outside the file ``IndexError``, with the reader's messages.
    """
    from spectramr.data.readers import Selector
    from spectramr.data.readers.reader_backend import NATIVE_READERS

    selector = Selector(index=slice_index_tuple(slice_index), key=key)
    return NATIVE_READERS["hdf5"](Path(path), selector, None)


def read_h5_kspace_native(path: Path, slice_index: int | None = None) -> np.ndarray:
    """``path``'s ``kspace`` dataset (or one slice) through the native reader, held complex.
    """
    return _hold_complex(read_h5_dataset_native(path, "kspace", slice_index).array.numpy())


def read_tensor_native(p: Path) -> torch.Tensor:
    """A ``.npy``, ``.pt`` or NIfTI file as the facade's Rust reader returns it.

    No dtype change, so callers keep their own downcast. A ``.pt`` holding anything but a
    tensor raises.
    """
    from spectramr.data.readers import read

    return read(p).array


def _h5_header_and_attrs(path: Path) -> tuple[Any, dict]:
    """The raw ``ismrmrd_header`` (dataset or root attribute) and a copy of the root attributes.

    Probed once per file version: every slice of a volume shares them.
    """
    from spectramr.data.readers import containers
    from spectramr.data.readers.file_facts import file_fact

    def resolve() -> tuple[Any, dict]:
        attrs = containers.read_attrs(path, arrays=True)
        return containers.read_ismrmrd_header(path, attrs), attrs

    header, attrs = file_fact(path, "ismrmrd_header_and_attrs", resolve)
    return header, dict(attrs)


def _hold_real(t: torch.Tensor) -> torch.Tensor:
    """Hold a REAL floating tensor in the run's precision; leave everything else alone.

    By default a float64 store becomes float32, so a double-stored ``.npy`` does not upcast
    the float32 model downstream. Complex tensors (coil maps, k-space) are not touched here.
    """
    if t.is_floating_point():
        return active_precision().cast(t)
    return t


class BaseIOStrategy(ABC):
    """Abstract base for file I/O strategies."""

    @abstractmethod
    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        """
        Reads a file and returns a standardized dictionary.

        Must return: {'data': torch.Tensor, ...}
        Optional keys: 'kspace', 'affine', 'header', 'metadata'
        """
        pass

    def load_sensitivity(self, path: str) -> torch.Tensor:
        """Default handler for sensitivity maps (usually .pt or .npy)."""
        p = Path(path)
        if p.suffix not in (".pt", ".npy"):
            raise ValueError(f"Unsupported sensitivity map format: {p.suffix}")
        return load_tensor_from_file(p)


class FastMRIH5Strategy(BaseIOStrategy):
    """
    Handles FastMRI .h5 files (Multi-coil K-space).

    Returns 'kspace' (complex) and 'data' (RSS reconstruction target).

    FastMRI layouts:
        - Single-coil: kspace=(Slices, H, W), rss=(Slices, H, W)
        - Multi-coil: kspace=(Slices, Coils, H, W), rss=(Slices, H, W)
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        # SAFETY CHECK: If path is clearly NIfTI, this is a config mismatch and
        # must be surfaced — do NOT silently delegate (NN#3 / pitfall #9).
        path_str = str(path).lower()
        if path_str.endswith((".nii", ".nii.gz")):
            raise ValueError(
                f"FastMRIH5Strategy received a NIfTI path: '{path}'. "
                "Use io_strategy='nifti' or io_strategy='auto' for NIfTI files. "
                "FastMRIH5Strategy only handles .h5 files."
            )

        slice_idx = metadata["slice_index"] if metadata and "slice_index" in metadata else None
        return self._load_native(Path(path), slice_idx)

    def _load_native(self, path: Path, slice_idx: int | None) -> dict[str, Any]:
        """:meth:`load` with k-space and target read by the Rust reader; the header and file
        attributes are probed once per file version (:func:`_h5_header_and_attrs`)."""
        try:
            kspace_t = self._held_kspace(read_h5_kspace_native(path, slice_idx))
        except KeyError:  # no 'kspace' dataset, as on the python branch
            kspace_t = None
        target_t = None
        for key in ("reconstruction_rss", "reconstruction_esc"):
            try:
                record = read_h5_dataset_native(path, key, slice_idx)
            except KeyError:
                continue
            target_t = _hold_real(record.array)
            break
        header, file_metadata = self._header_and_metadata(path, slice_idx)
        return self._result(kspace_t, target_t, header, file_metadata)

    @staticmethod
    def _held_kspace(kspace_np: np.ndarray) -> torch.Tensor:
        """K-space held in the run's precision; a trailing (real, imag) pair becomes complex."""
        kspace_t = torch.from_numpy(kspace_np)
        if not torch.is_complex(kspace_t) and kspace_t.shape[-1] == 2:
            return active_precision().complex_from_pair(kspace_t)
        return _hold_real(kspace_t)

    @staticmethod
    def _header_and_metadata(path: Path, slice_idx: int | None) -> tuple[Any, dict]:
        header, metadata = _h5_header_and_attrs(path)
        if header is None:
            logger.warning(
                f"[H5-LOAD] Missing 'ismrmrd_header' in {path}. "
                "This is required for accurate physics simulation (M4Raw/FastMRI)."
            )
        if slice_idx is not None:
            metadata["slice_index"] = slice_idx
        return header, metadata

    @staticmethod
    def _result(kspace_t: Any, target_t: Any, header: Any, metadata: dict) -> dict[str, Any]:
        result: dict[str, Any] = {"metadata": metadata}
        if header is not None:
            result["header"] = header
        result["kspace"] = kspace_t
        result["data"] = target_t
        result["affine"] = np.eye(4)  # Identity for H5 (no spatial info)
        return result

    @staticmethod
    def load_reference_volume(path: str | Path) -> dict[str, Any]:
        """The clean reference volume + its ISMRMRD header, WITHOUT reading k-space.

        ``load()`` reads every dataset in the file. A fastMRI brain multicoil volume is
        ~500 MB of k-space wrapping a ~13 MB ``reconstruction_rss``, so using ``load()``
        to export the reference is a ~40x read amplification -- half a terabyte of IO
        across the annotated cohort, for data that is thrown away.

        Returns ``data`` as ``[S, H, W]`` (the on-disk order: axis 0 is slices) plus the
        raw ``header``, which is the only place voxel spacing exists -- an h5 has no
        affine. See ``spectramr.data.nifti_export``.
        """
        from spectramr.data.readers.containers import has_member

        key = next(
            (k for k in ("reconstruction_rss", "reconstruction_esc") if has_member(path, k)), None
        )
        if key is None:
            raise KeyError(
                f"{path} has no reconstruction_rss/_esc: there is no clean reference "
                "to segment or to grade against."
            )
        data = _hold_real(read_h5_dataset_native(Path(path), key).array)
        header, attrs = _h5_header_and_attrs(Path(path))
        return {"data": data, "header": header, "metadata": attrs}

    @staticmethod
    def load_torchio_tensor(
        path: str | Path,
        key_precedence: tuple[str, ...] = ("kspace", "reconstruction_rss", "data"),
    ) -> torch.Tensor:
        """Read the first available dataset from an H5 file and shape it
        for ``tio.ScalarImage``.

        Keeps the h5py read inside the canonical data layer (data-loading
        SSOT). Key precedence:

        1. Walk ``key_precedence`` and use the first key that exists.
        2. A single-dataset file is read as-is; several datasets with no
           preferred key raise (``containers.resolve_key``).
        3. Stack complex arrays into ``[2, H, W]`` (real/imag).
        4. Promote ``[H, W]`` slices to ``[1, H, W]``.

        Returns a CPU tensor suitable for ``tio.ScalarImage(tensor=...)``.
        """
        from spectramr.data.readers.containers import resolve_key

        key = resolve_key(path, key_precedence)
        data = read_h5_dataset_native(Path(path), key).array.numpy()

        if np.iscomplexobj(data):
            data = np.stack([data.real, data.imag], axis=0)
        elif data.ndim == 2:
            data = data[np.newaxis, ...]

        return active_precision().cast(torch.from_numpy(data))


def _nifti_spacing_mm(affine: Any) -> tuple[float, float, float]:
    """``(slice, row, col)`` from a NIfTI affine: voxel axes are (row, col, slice) on disk."""
    from spectramr.data.nifti_export import zooms_from_affine

    row, col, slc = zooms_from_affine(affine)
    return (slc, row, col)


class NiftiStrategy(BaseIOStrategy):
    """
    Handles .nii.gz files (Brain, Prostate volumes).

    Used for Experiment 32 (Image Translation).
    NIfTI is usually (W, H, D). TorchIO expects (C, W, H, D).
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        from spectramr.data.readers import read

        slice_idx = metadata.get("slice_index") if metadata else None
        selector = None
        if slice_idx is not None:
            # Depth is axis 2, the axis the index builder counts; on a 4-D (W, H, D, C) file the last axis is channels.
            # Only a NIfTI has that header: another format routed here keeps its own reader's refusal.
            from spectramr.data.readers.headers import nifti_header
            from spectramr.data.readers.registry import resolve_reader

            is_nifti = resolve_reader(path).name == "nifti"
            rank = len(nifti_header(Path(path))[0].shape) if is_nifti else 0
            selector = (slice(None), slice(None), slice_idx) if rank >= 4 else (Ellipsis, slice_idx)
        record = read(path, selector)
        tensor = record.array.to(active_precision().float_dtype(record.array.dtype))

        # Ensure Channel Dimension:
        # 2D Slice: (W, H) -> (1, W, H, 1) or (1, W, H) - TorchIO expects (C, W, H, D) usually?
        # TorchIO 2D images are usually (C, W, H, 1)

        if tensor.ndim == 2:
            # (W, H) -> (1, W, H, 1)
            tensor = tensor.unsqueeze(0).unsqueeze(-1)
        elif tensor.ndim == 3:
            # Case 1: Was 3D volume (W, H, D) -> (1, W, H, D)
            if slice_idx is None:
                tensor = tensor.unsqueeze(0)
            # Case 2: Was 2D slice with channels (W, H, C) -> (C, W, H, 1)
            else:
                # If we sliced a 4D vol (W, H, D, C) at D=idx -> (W, H, C)
                tensor = tensor.permute(2, 0, 1).unsqueeze(-1)
        elif tensor.ndim == 4:
            # (W, H, D, C) -> (C, W, H, D)
            tensor = tensor.permute(3, 0, 1, 2)

        final_shape = tensor.shape
        return {
            "data": tensor,
            "affine": np.array(record.attrs["affine"]),
            "metadata": {
                "shape": final_shape,
                "original_shape": record.attrs["shape_on_disk"],
                "slice_index": slice_idx,
            },
        }

    @staticmethod
    def load_reference_volume(path: str | Path) -> dict[str, Any]:
        """The whole volume as ``[S, H, W]`` plus its voxel spacing ``(slice, row, col)`` mm.

        The slice axis is the LAST on disk, as ``load`` and MRIxFields index it
        (``dataobj[..., i]``). Spacing comes from the affine; the acquisition sidecar
        is read by the caller.
        """
        from spectramr.data.readers import read

        record = read(path)
        data = record.array.to(active_precision().float_dtype(record.array.dtype))
        return {"data": data.movedim(-1, 0), "spacing_mm": _nifti_spacing_mm(record.attrs["affine"])}

    @staticmethod
    def read_spacing_mm(path: str | Path) -> tuple[float, float, float]:
        """``(slice, row, col)`` mm from the affine alone; no voxel is decoded."""
        from spectramr.data.readers import read_headers

        return _nifti_spacing_mm(read_headers(path)[0].affine)


class DicomStrategy(BaseIOStrategy):
    """Handles DICOM folders or individual DICOM files.

    Reads through ``spectramr_io``, which stacks a series into a volume.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        """Load DICOM data from file or directory.

        Args:
            path: Path to DICOM file or directory containing series
            metadata: Optional metadata hints

        Returns:
            Dictionary with 'data' tensor and metadata
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"DICOM path not found: {path}")
        return load_dicom_native(p, metadata)


class BartCflStrategy(BaseIOStrategy):
    """Reads BART ``.cfl``/``.hdr`` pairs (non-Cartesian / multi-coil k-space).

    BART stores a complex array as two sibling files: a ``.hdr`` text header
    carrying the dimension vector and a ``.cfl`` raw little-endian ``complex64``
    payload in **Fortran (column-major)** order. This reader is a *pure format
    decoder* — it returns the raw complex array plus the BART dim vector and
    makes **no** assumption about which dims are readout / coil / echo / frame.
    That mapping is dataset-specific and is configured explicitly downstream via
    ``data.bart.bart_dim_map`` (see spec E2); the reader never silently reshapes,
    squeezes, or invents a recon target (CLAUDE.md pitfall #9: no silent
    fallback).

    Accepts either the ``.cfl`` path or BART's bare basename (no suffix). Returns
    ``{'data': complex tensor, 'header': {'bart_dims': [...]},
    'metadata': {'format': 'bart_cfl', ...}}``.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        """Decode a BART ``.cfl``/``.hdr`` pair into the standard IO dict."""
        p = Path(path)
        # BART addresses arrays by basename; tolerate an explicit ``.cfl`` too.
        base = p.with_suffix("") if p.suffix == ".cfl" else p
        hdr_path = base.with_suffix(".hdr")
        cfl_path = base.with_suffix(".cfl")

        if not hdr_path.is_file():
            raise FileNotFoundError(
                f"BART header not found for {path!r}: expected {hdr_path}. "
                "A .cfl without its .hdr cannot be reshaped — refusing to guess "
                "(CLAUDE.md pitfall #9: no silent fallback)."
            )
        if not cfl_path.is_file():
            raise FileNotFoundError(f"BART payload not found: {cfl_path}")

        return self._load_native(cfl_path, metadata)

    def _load_native(self, cfl_path: Path, metadata: dict | None) -> dict[str, Any]:
        """The same pair through the Rust reader: F-contiguous, so ``canonicalize_bart_array``'s
        permute is the only copy."""
        from spectramr.data.readers import read

        record = read(cfl_path)
        out_meta = dict(metadata or {})
        out_meta["format"] = "bart_cfl"
        out_meta["source_path"] = str(cfl_path)
        return {
            "data": active_precision().cast(record.array),
            "header": {"bart_dims": [int(d) for d in record.attrs["bart_dims"]]},
            "metadata": out_meta,
        }
    @staticmethod
    def _parse_dims(text: str) -> list[int]:
        """Extract the BART dimension vector from a ``.hdr`` text body.

        The first non-comment, non-blank line is the space-separated dim vector.
        """
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                return [int(tok) for tok in stripped.split()]
            except ValueError as exc:
                raise ValueError(f"Malformed BART header dimension line: {stripped!r}") from exc
        raise ValueError("BART header contains no dimension line.")


class IsmrmrdStrategy(BaseIOStrategy):
    """Reads ISMRMRD ``.mrd`` raw-acquisition containers (spec E1).

    ISMRMRD stores raw MR acquisitions in an HDF5 group (default ``dataset``)
    holding a structured ``data`` array — one row per acquisition with a
    ``head`` (``AcquisitionHeader``), a variable-length ``traj`` (trajectory),
    and a variable-length ``data`` (interleaved real/imag k-space) — plus an
    ``xml`` ISMRMRD header. This reader decodes the container with ``h5py``
    directly (no ISMRMRD C++/Python dependency) by addressing header fields *by
    name*, so it works on both real files and minimal fixtures.

    It is a *pure decoder*: it assembles the acquisitions into a complex k-space
    tensor ``[n_acq, n_coil, n_samp]`` plus an optional trajectory
    ``[n_acq, n_samp, ndim]`` and parses the XML encoding header. It **raises**
    rather than guessing when the container layout is unrecognised or the
    acquisitions are ragged (varying samples/channels) — pitfall #9.
    """

    def load(
        self, path: str, metadata: dict | None = None, include: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        """Decode an ISMRMRD ``.mrd`` container into the standard IO dict.

        The acquisitions come from the facade: imaging rows only, cropped by discard_pre/post,
        plus the ``include`` categories.
        """
        return self._load_native(path, metadata, include)

    def _load_native(
        self, path: str, metadata: dict | None, include: tuple[str, ...]
    ) -> dict[str, Any]:
        from spectramr.data.readers import Selector, read

        record = read(path, Selector(include=tuple(include)))
        attrs: dict[str, Any] = dict(record.attrs)
        if "xml" not in attrs:
            raise ValueError(f"No ISMRMRD group (dataset/data with dataset/xml) in {path}")
        plan = active_precision()
        kspace = plan.cast(record.array)
        traj = attrs.get("trajectory")
        header = self._parse_header(attrs["xml"])
        header["n_acquisitions"] = int(kspace.shape[0])
        out_meta = dict(metadata or {})
        out_meta["format"] = "ismrmrd"
        out_meta["source_path"] = str(Path(path))
        result: dict[str, Any] = {
            "data": kspace,
            "kspace": kspace,
            "header": header,
            "metadata": out_meta,
        }
        if traj is not None:
            traj_t = torch.as_tensor(np.ascontiguousarray(traj))
            result["trajectory"] = traj_t.to(plan.coordinate_dtype(traj_t.dtype))
        return result

    @classmethod
    def is_ismrmrd_h5(cls, path: str | Path) -> bool:
        """True if ``path`` is an HDF5 holding an ISMRMRD container (a group with
        both ``data`` and ``xml``).

        ISMRMRD is often distributed as ``.h5`` (e.g. kasper's monitored spiral
        raw data), which would otherwise route to ``FastMRIH5Strategy``. This
        lets ``AutoDetectStrategy`` route it here instead. Reads only the group
        structure, not the payload.
        """
        from spectramr.data.readers.formats import is_ismrmrd_container

        return is_ismrmrd_container(Path(path))

    @classmethod
    def _parse_header(cls, xml_raw: Any) -> dict[str, Any]:
        """Extract trajectory + encoded matrix size from the ISMRMRD XML.

        Header parsing is provenance, not the correctness path: missing fields
        degrade to ``None`` and a malformed body records ``parsed=False`` rather
        than raising (the *acquisitions* are what must decode correctly).
        """
        text = header_text(xml_raw)
        header: dict[str, Any] = {"raw_xml_present": bool(text)}
        try:
            fields = read_ismrmrd_header(text)
        except ValueError:
            header["parsed"] = False
            return header
        header["trajectory"] = fields["trajectory"]
        if fields["encoded_matrix"] is not None:
            header["encoded_matrix"] = list(fields["encoded_matrix"])
        header["parsed"] = True
        return header


class MatStrategy(BaseIOStrategy):
    """Reads one variable of a MATLAB ``.mat`` (v7.3 or v5) through ``spectramr_io`` (4D-flow / OCMR).

    ``metadata['mat_key']`` names the variable by a dotted path (``'D.kb'``); the Rust reader
    decodes one variable per call, so a call without it raises. Axes are as stored: MATLAB's
    for v5, the HDF5 dataspace's (reversed) for v7.3; nothing is transposed here.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        """Decode a MATLAB ``.mat`` (v7.3 or v5) into ``{data, variables, metadata}``."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"MAT file not found: {p}")
        return self._load_native(p, metadata)

    def _load_native(self, p: Path, metadata: dict | None) -> dict[str, Any]:
        """One variable (``metadata['mat_key']``, dots as ``/``) through the Rust reader.

        Complex values with an inf or NaN imaginary part, or a negative zero, differ from
        ``real + 1j * imag`` arithmetic (spectramr_io's ``tests/test_mat_golden.py``).
        """
        from spectramr.data.readers import Selector, read

        mat_key = (metadata or {}).get("mat_key")
        if not mat_key:
            raise NotImplementedError(
                f"MAT {p} needs metadata mat_key: the Rust reader decodes one variable per call"
            )
        record = read(p, Selector(key=str(mat_key).replace(".", "/")))
        out_meta = dict(metadata or {})
        out_meta["format"] = record.attrs["mat_format"]
        out_meta["source_path"] = str(p)
        return {
            "data": active_precision().cast(record.array),
            "metadata": out_meta,
        }

class TwixStrategy(BaseIOStrategy):
    """Reads Siemens TWIX ``.dat`` raw-acquisition files (phase-cycled bSSFP / oracle_bssfp).

    The decoding is ``spectramr_io``'s (:func:`load_twix_native`): the imaging measurement's
    *flat* complex k-space ``[n_acq, n_coil, n_samp]`` as a torch tensor. Like
    :class:`IsmrmrdStrategy` it does **not** grid the acquisitions into a ``[Lin, Par, …]``
    volume (pitfall #9: no silent reshape). VB-format k-space is refused.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        """Decode a TWIX ``.dat`` into ``{data, kspace, line_indices, header, metadata}``."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"TWIX file not found: {p}")
        return load_twix_native(p, metadata)


class AutoDetectStrategy(BaseIOStrategy):
    """Automatic file format detection based on extension.

    This strategy routes to the correct handler based on file path,
    preventing issues like h5py trying to open NIfTI files.
    """

    def load(self, path: str, metadata: dict | None = None) -> dict[str, Any]:
        p = Path(path)
        suffix = p.suffix.lower()

        # Handle compound extensions like .nii.gz
        if suffix == ".gz" and p.stem.endswith(".nii"):
            suffix = ".nii.gz"

        # Route based on extension
        if suffix == ".h5":
            # ISMRMRD is commonly distributed as .h5 (e.g. kasper monitored
            # spiral); sniff the container structure so it routes to the right
            # reader instead of always FastMRIH5.
            strategy = (
                IsmrmrdStrategy() if IsmrmrdStrategy.is_ismrmrd_h5(path) else FastMRIH5Strategy()
            )
        elif suffix in (".nii", ".nii.gz"):
            strategy = NiftiStrategy()
        elif suffix in (".cfl", ".hdr"):
            strategy = BartCflStrategy()
        elif suffix == ".mrd":
            strategy = IsmrmrdStrategy()
        elif suffix == ".mat":
            strategy = MatStrategy()
        elif suffix == ".dat":
            strategy = TwixStrategy()
        elif suffix in ITK_VOLUME_SUFFIXES:
            strategy = ItkVolumeStrategy()
        elif suffix in (".dcm", ".dicom", ".ima") or p.is_dir():
            # ``.ima`` is Siemens' uppercase DICOM export extension (lower-cased above).
            strategy = DicomStrategy()
        else:
            # No silent fallback (CLAUDE.md pitfall #9/#10): an unrecognised
            # extension must fail loud rather than be handed to nibabel, which
            # would either raise a confusing internal error or mis-decode a
            # magic-bearing file. (The old warn-and-default-to-NIfTI also
            # mis-routed extensionless DICOM exports.)
            raise ValueError(
                f"Unrecognised file extension {suffix!r} for {path!r}: no IO "
                f"reader is registered for it. Known: .h5/.mrd/.nii(.gz)/.cfl/"
                f".hdr/.mat/.dat/{'/'.join(ITK_VOLUME_SUFFIXES)}/.dcm/.ima or a DICOM directory."
            )

        return strategy.load(path, metadata)


class IOStrategyFactory:
    """Factory to dispatch the correct strategy."""

    _registry = {
        "fastmri_h5": FastMRIH5Strategy,
        "fastmri": FastMRIH5Strategy,
        "fastmri_kspace": FastMRIH5Strategy,
        "fastmri_knee": FastMRIH5Strategy,
        "fastmri_brain": FastMRIH5Strategy,
        "nifti": NiftiStrategy,
        "paired_nifti": NiftiStrategy,
        "m4raw": AutoDetectStrategy,  # Use auto-detect for m4raw (may have mixed formats)
        "dicom": DicomStrategy,
        "bart": BartCflStrategy,  # BART .cfl/.hdr non-Cartesian / multi-coil k-space (E2)
        "bart_cfl": BartCflStrategy,
        "ismrmrd": IsmrmrdStrategy,  # ISMRMRD .mrd raw-acquisition container (E1)
        "mrd": IsmrmrdStrategy,
        "mat": MatStrategy,  # MATLAB v7.3/v5 .mat container (4D-flow / OCMR)
        "matlab": MatStrategy,
        "twix": TwixStrategy,  # Siemens TWIX .dat raw acquisition (oracle_bssfp / phase-cycled bSSFP)
        "dat": TwixStrategy,
        "metaimage": ItkVolumeStrategy,  # .mha/.mhd through the reader facade
        "nrrd": ItkVolumeStrategy,  # .nrrd/.nhdr through the reader facade
        "auto": AutoDetectStrategy,  # Explicit auto-detect option
    }

    @classmethod
    def get(cls, strategy_name: str, **kwargs) -> BaseIOStrategy:
        """Get an IO strategy by name."""
        if strategy_name not in cls._registry:
            raise ValueError(
                f"Unknown IO Strategy: {strategy_name}. Available: {list(cls._registry.keys())}"
            )
        return cls._registry[strategy_name]()

    @classmethod
    def register(cls, name: str, strategy_class: type) -> None:
        """Register a new IO strategy."""
        cls._registry[name] = strategy_class


def load_tensor_from_file(path: str | Path, h5_keys: Sequence[str] | None = None) -> torch.Tensor:
    """Load a single tensor from a file, dispatching on suffix.

    Keeps the "any-format → torch.Tensor" surface in one place (CLAUDE.md pitfall #11:
    data-loading SSOT under ``src/data/``).

    Supported suffixes: ``.pt``, ``.npy``, ``.nii`` / ``.nii.gz``, ``.h5`` /
    ``.hdf5``.

    Args:
        path: Local filesystem path.
        h5_keys: Optional ordered preference of dataset keys to read from an
            HDF5 file (e.g. ``("kspace", "reconstruction_rss", "data")``). The
            first key present in the file wins. A file with exactly one dataset
            is read as-is; a file with several datasets and no matching key is
            an error. Ignored for non-HDF5.

    Returns:
        ``torch.Tensor`` with the file contents.

    Raises:
        ValueError: If the suffix isn't one of the supported formats, or an HDF5
            file holds several datasets and none of ``h5_keys`` is among them.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    # Normalise compound extension: Path('foo.nii.gz').suffix == '.gz'
    if suffix == ".gz" and p.stem.lower().endswith(".nii"):
        suffix = ".nii.gz"

    if suffix in (".pt", ".npy"):
        return _hold_real(read_tensor_native(p))
    if suffix in (".nii", ".nii.gz"):
        array = read_tensor_native(p)
        return array.to(active_precision().float_dtype(array.dtype))
    if suffix in (".h5", ".hdf5"):
        from spectramr.data.readers.containers import resolve_key

        key = resolve_key(p, h5_keys)
        return _hold_real(read_h5_dataset_native(p, key).array)
    raise ValueError(f"Unsupported file format: {suffix} ({p})")


def load_h5_dataset_if_present(path: str | Path, key: str) -> torch.Tensor | None:
    """Read ONE named dataset from an HDF5 file, or ``None``.

    Unlike :func:`load_tensor_from_file`, whose ``h5_keys`` is a *preference*
    that falls back to the first key in the file when none match, this never
    returns a different dataset than the one asked for. That is the property a
    sidecar read needs: asking for ``"mask"`` on a file that has none must say
    "absent", never hand back the k-space under the mask's name.

    Args:
        path: Local filesystem path. A non-HDF5 suffix yields ``None``.
        key: Exact dataset name.

    Returns:
        The dataset as a tensor (float64 downcast like every other reader
        here), or ``None`` when the file is not HDF5 or lacks ``key``.
    """
    p = Path(path)
    if p.suffix.lower() not in (".h5", ".hdf5"):
        return None
    from spectramr.data.readers.containers import has_member

    if not has_member(p, key):
        return None
    return _hold_real(read_h5_dataset_native(p, key).array)


@functools.cache
def _nifti_proxy_module():
    """The extension's proxy submodule, resolved once; absent, it raises at the first call."""
    from spectramr.core.native_extension import extension_submodule

    return extension_submodule("the lazy NIfTI proxy", "nifti_proxy", ("NiftiProxy",))


def lazy_load_nifti(path):
    # type signature: path: str | pathlib.Path -> spectramr_io.NiftiProxy
    # (Plain annotation kept off the def line because this module is imported under Python
    # without ``from __future__ import annotations``.)
    """Return a ``spectramr_io.NiftiProxy`` of a ``.nii`` / ``.nii.gz`` WITHOUT loading the data.

    Construction reads the header only. ``.shape``, ``.affine`` and ``.dtype`` come from it, and
    ``proxy[selection]`` reads just the selected region, so a caller can stream a volume too large
    for memory; the eager ``NiftiStrategy.load()`` returns the full array instead.
    """
    return _nifti_proxy_module().NiftiProxy(path)

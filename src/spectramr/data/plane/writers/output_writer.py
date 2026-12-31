"""``OutputWriter``: frame handling, channel split, names and formats, with the per-channel
``x * scale + offset`` and the dtype cast fused into one ``cast_output`` pass (float64 arithmetic)
and the encode and publish by the plane ``WriterService``.

Two cases raise: a NaN bound for an integer channel dtype (naming the file) and a complex volume
in a multi-channel split.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.config.schemas.data import ModeOutputSchema, OutputChannelSchema
from spectramr.data.plane.writers.dicom_series import write_prediction_series
from spectramr.data.plane.writers.service import WRITER
from spectramr.data.readers.dicom_volumes import DicomSource

__all__ = ["OutputWriter", "write_output"]


def _apply_channel_transform(
    channel_tensor: np.ndarray, channel: OutputChannelSchema
) -> np.ndarray:
    """``cast(x.astype(float64) * scale + offset, dtype)`` in one pass."""
    return WRITER.cast(
        channel_tensor, channel.dtype, scale=float(channel.scale), offset=float(channel.offset)
    )


def _to_numpy(tensor: Any) -> np.ndarray:
    """Normalize input to numpy, detaching from the autograd graph."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _permute_to_frame_axis(volume: np.ndarray, source_axis: int, target_axis: int) -> np.ndarray:
    """Move the frame axis from source position to target position (a view)."""
    if source_axis == target_axis:
        return volume
    axes = list(range(volume.ndim))
    axes.pop(source_axis)
    axes.insert(target_axis, source_axis)
    return np.transpose(volume, axes)


def _restore_frame_order(
    volume: np.ndarray, frame_order: list[int] | None, frame_axis_in: int
) -> np.ndarray:
    """Permute the frame axis to original index order (``np.take``: a copy).

    Dormant in production: no caller passes ``frame_order``.
    """
    if frame_order is None or frame_order == list(range(len(frame_order))):
        return volume
    inverse = [0] * len(frame_order)
    for new_pos, original_idx in enumerate(frame_order):
        inverse[original_idx] = new_pos
    return np.take(volume, inverse, axis=frame_axis_in)


class OutputWriter:
    """Config-driven inference output writer.

    Args:
        config: Populated :class:`ModeOutputSchema` (``data.modes.infer.output``).
        output_dir: Directory under which all writes land.
    """

    def __init__(self, config: ModeOutputSchema, output_dir: str | Path):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        #: ``format: dicom``: what the library reports per series (UID, quantisation), for provenance.
        self.dicom_reports: list[dict[str, Any]] = []

    def write(
        self,
        tensor: Any,
        subject_id: str,
        file_id: str | None = None,
        frame_order: list[int] | None = None,
        affine: np.ndarray | None = None,
        idx: int = 0,
        extra_placeholders: dict[str, Any] | None = None,
    ) -> list[Path]:
        """Write one prediction; returns the paths (one per channel when multi-channel)."""
        written = self.emit(
            tensor, subject_id, file_id, frame_order, affine, idx, extra_placeholders
        )
        return [path for path, _ in written]

    def emit(
        self,
        tensor: Any,
        subject_id: str,
        file_id: str | None = None,
        frame_order: list[int] | None = None,
        affine: np.ndarray | None = None,
        idx: int = 0,
        extra_placeholders: dict[str, Any] | None = None,
        source: DicomSource | None = None,
    ) -> list[tuple[Path, np.ndarray]]:
        """Write one prediction and return each path with the array it holds.

        ``source`` is the DICOM volume the input came from; only a DICOM output reads it.
        """
        volume = _to_numpy(tensor)
        if volume.ndim < 3:
            raise ValueError(f"OutputWriter expects at least 3D arrays; got shape {volume.shape}.")
        if self.config.temporal.enabled:
            if frame_order is not None and self.config.temporal.preserve_frame_order:
                volume = _restore_frame_order(volume, frame_order, frame_axis_in=0)
            volume = _permute_to_frame_axis(
                volume, source_axis=0, target_axis=self.config.temporal.frame_axis_out
            )
        paths_written: list[tuple[Path, np.ndarray]] = []
        if self.config.multi_channel.enabled:
            channels = self.config.multi_channel.channels
            n_channels = volume.shape[0]
            if n_channels != len(channels):
                raise ValueError(
                    f"Multi-channel output: tensor has {n_channels} channels "
                    f"but config declares {len(channels)} "
                    f"({[c.name for c in channels]}). Channel count mismatch "
                    "is almost always a model/config drift bug."
                )
            for c_idx, channel in enumerate(channels):
                try:
                    transformed = _apply_channel_transform(volume[c_idx], channel)
                except ValueError as e:  # transform first, then the name
                    name = self._resolve_filename(
                        subject_id, file_id, channel.name, idx, extra_placeholders
                    )
                    raise ValueError(f"{self._path(name)}: {e}") from e
                name = self._resolve_filename(
                    subject_id, file_id, channel.name, idx, extra_placeholders
                )
                written = self._write_one(name, transformed, affine, channel.name, source)
                paths_written.append((written, transformed))
        else:
            name = self._resolve_filename(subject_id, file_id, "pred", idx, extra_placeholders)
            transformed = WRITER.cast(volume, "float32")
            written = self._write_one(name, transformed, affine, "", source)
            paths_written.append((written, transformed))
        return paths_written

    def _resolve_filename(
        self,
        subject_id: str,
        file_id: str | None,
        name: str,
        idx: int,
        extras: dict[str, Any] | None,
    ) -> str:
        placeholders: dict[str, Any] = {
            "subject_id": subject_id,
            "file_id": file_id or subject_id,
            "name": name,
            "idx": idx,
        }
        if extras:
            placeholders.update(extras)
        return self.config.filename_template.format(**placeholders)

    def _path(self, basename: str) -> Path:
        return self.output_dir / f"{basename}{self.extension}"

    def _write_one(
        self,
        basename: str,
        volume: np.ndarray,
        affine: np.ndarray | None,
        channel: str,
        source: DicomSource | None,
    ) -> Path:
        path = self._path(basename)
        if self.config.format == "dicom":
            identity = self.config.dicom_identity
            self.dicom_reports.append(
                write_prediction_series(
                    path, volume, affine, channel=channel, source=source, identity=identity
                )
            )
            return path
        WRITER.write_volume(path, volume, affine)
        return path

    @property
    def extension(self) -> str:
        """What the name of every output ends in; none for a DICOM folder."""
        return {"nifti": ".nii.gz", "h5": ".h5", "npy": ".npy", "dicom": ""}[self.config.format]


def write_output(
    tensor: Any,
    config: ModeOutputSchema,
    output_dir: str | Path,
    subject_id: str,
    file_id: str | None = None,
    frame_order: list[int] | None = None,
    affine: np.ndarray | None = None,
    idx: int = 0,
) -> list[Path]:
    """One-shot functional wrapper around :class:`OutputWriter`."""
    writer = OutputWriter(config=config, output_dir=output_dir)
    return writer.write(
        tensor=tensor,
        subject_id=subject_id,
        file_id=file_id,
        frame_order=frame_order,
        affine=affine,
        idx=idx,
    )

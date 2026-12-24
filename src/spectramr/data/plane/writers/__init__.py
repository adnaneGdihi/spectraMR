"""The writers: ``WriterService`` and its native encoders, one per format, no backend selector."""

from spectramr.data.plane.writers.registry import encoder_for, register_writer, writer_formats
from spectramr.data.plane.writers.service import (
    OUTPUT_DTYPES,
    WRITER,
    VolumeLayout,
    WriterService,
    format_for,
    writer_backend_provenance,
)

__all__ = [
    "OUTPUT_DTYPES",
    "WRITER",
    "VolumeLayout",
    "WriterService",
    "encoder_for",
    "format_for",
    "register_writer",
    "writer_backend_provenance",
    "writer_formats",
]

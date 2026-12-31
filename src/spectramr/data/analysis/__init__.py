"""What an analysis (``spectramr analyse``) reads and writes: the records and their file kinds."""

from spectramr.data.analysis.kinds import KINDS, Kind, get_kind
from spectramr.data.analysis.records import Gradients, Image, Pulse, Sequence, Streamlines, Table

__all__ = [
    "KINDS",
    "Gradients",
    "Image",
    "Kind",
    "Pulse",
    "Sequence",
    "Streamlines",
    "Table",
    "get_kind",
]

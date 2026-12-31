"""What the scanner twin takes from the installed ``spectramr_io``, refused by name if absent."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from importlib.metadata import version
from typing import Any

from spectramr.core.native_extension import extension_submodule

__all__ = [
    "encoded_text",
    "part",
    "sequences",
    "twin_library",
    "with_fields",
]


@lru_cache(maxsize=1)
def _installed() -> str:
    """``version`` reads the package's metadata from disk, and every scan asks for the library."""
    return version("spectramr-io")


def twin_library() -> tuple[Any, Any, Any]:
    """``(pulseq, scanner_twin, patient_twin)``; raises naming what the installed library lacks."""
    user = (
        "data.dataset_type: scanner_twin needs a spectramr_io build with pulseq, scanner_twin and "
        f"patient_twin (installed: {_installed()})"
    )
    return (
        extension_submodule(user, "pulseq", ("read_pulseq", "write_spin_echo")),
        extension_submodule(user, "scanner_twin", ("scan", "ScannerCondition")),
        extension_submodule(user, "patient_twin", ("render_patient", "list_patients")),
    )


def part(knob: str, module: str, names: tuple[str, ...]) -> Any:
    """``spectramr_io.<module>`` for ``data.scanner_twin.<knob>``; raises when it lacks ``names``."""
    user = f"data.scanner_twin.{knob} needs a spectramr_io with {module}.{', '.join(names)}"
    return extension_submodule(user, module, names)


def with_fields(maps: Any, **new: Any) -> Any:
    """``maps`` with ``new`` fields, on every layer of a slab too."""
    if hasattr(maps, "layers"):
        new = {**new, "layers": tuple(with_fields(m, **new) for m in maps.layers)}
    return replace(maps, **new)


def sequences() -> tuple[Any, Any]:
    """``(sequence_library, sequence_encoding)``, for any protocol but the closed-form spin echo."""
    knob = "protocols.*.family"
    return (
        part(knob, "sequence_library", ("write_sequence",)),
        part(knob, "sequence_encoding", ("encode", "played_kspace")),
    )


def encoded_text(text: str, ideal_spoiling: bool, orders: tuple[int, ...] | None = None) -> Any:
    """The encoding of a ``.seq`` text on the pathway ``orders``; a library that cannot drop the signal is
    refused."""
    encode = sequences()[1].encode
    if orders is not None:
        return encode(text, ideal_spoiling=ideal_spoiling, orders=orders)
    if not ideal_spoiling:
        return encode(text)
    knob = "protocols.*.ideal_spoiling"
    if not hasattr(part(knob, "pulseq", ("PulseqSequence",)).PulseqSequence, "ideal_spoiling"):
        raise ValueError(
            f"data.scanner_twin.{knob} of a slice needs a spectramr_io whose read_pulseq takes "
            f"ideal_spoiling (installed: {_installed()})"
        )
    return encode(text, ideal_spoiling=True)

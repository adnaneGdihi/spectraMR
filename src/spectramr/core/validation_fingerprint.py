"""Fingerprints of what a cascading-validation rung scored, and the check across passes.

Arms are compared on validation scores, which only means something when every pass and
every arm scores the same input. The M4Raw cohort showed it can drift: the zero-filled PSNR
at R=8 changed at every resume and differed between arms, while the metric columns gave no
hint. Each rung therefore stamps a checksum of the masked input and mask it scored, and the
pipeline compares a pass against the last pass the run's own CSV recorded.

The checksum works on the float32 bit patterns, weighted by position, modulo a prime: it is
device- and family-independent for bit-identical inputs and reads no numerical tolerance as
"unchanged". It is a checksum, not a cryptographic hash: a change below float32 resolution, or
a rare residue collision, goes unseen.

A recorded value is scoped by the data-parallel world size and the number of batches it
covers (``w2.b15:<hash>``), because a pass over a different shard or batch count scores a
different set by construction; such passes are reported as not comparable, never as changed.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

__all__ = [
    "FINGERPRINT_KEY",
    "ValidationInputChangedError",
    "changed_fingerprints",
    "checksum_parameters",
    "combine_fingerprints",
    "input_checksum",
    "input_fingerprint",
    "recorded_fingerprints",
    "rescoped_fingerprints",
    "scoped_fingerprint",
]

#: Cascade-row column holding the rung's input fingerprint.
FINGERPRINT_KEY = "input_fingerprint"

_PRIME = 2_147_483_647  # 2**31 - 1: every product of two residues fits in int64
_WEIGHT = 40_503


class ValidationInputChangedError(RuntimeError):
    """A validation pass scored a different input than the run's previous pass."""


def _checksum(tensor: torch.Tensor) -> torch.Tensor:
    """Position-weighted sum of the float32 bit patterns modulo a prime, as a device scalar."""
    x = tensor.detach()
    if x.is_complex():
        x = torch.view_as_real(x)
    bits = x.to(torch.float32).contiguous().reshape(-1).view(torch.int32).to(torch.int64)
    bits = bits.remainder(_PRIME)
    weights = (
        torch.arange(bits.numel(), device=bits.device, dtype=torch.int64) * _WEIGHT + 1
    ).remainder(_PRIME)
    return (bits * weights).remainder(_PRIME).sum().remainder(_PRIME)


def checksum_parameters(model: nn.Module, names: Sequence[str]) -> str:
    """One checksum over the parameters and buffers of ``model`` named in ``names``.

    Order-independent in ``names`` (sorted first); raises ``KeyError`` for a name the model
    does not hold. Float32 bit patterns, so a float64 change below float32 resolution is
    unseen. One host transfer.
    """
    state = model.state_dict(keep_vars=True)
    missing = sorted(set(names) - set(state))
    if missing:
        raise KeyError(f"checksum_parameters: {len(missing)} name(s) not in the model: {missing[:5]}")
    ordered = sorted(set(names))
    return input_fingerprint(*(state[n] for n in ordered)) if ordered else input_fingerprint()


def input_checksum(*tensors: torch.Tensor | None) -> torch.Tensor:
    """Exact checksum of ``tensors`` (shape and content) as an int64 scalar on their device.

    Stays on the device, so stamping a rung costs no host sync; the pass's checksums are
    transferred once, when ``combine_fingerprints`` folds them.
    """
    device = next((t.device for t in tensors if t is not None), torch.device("cpu"))
    acc = torch.zeros((), dtype=torch.int64, device=device)
    for tensor in tensors:
        shape = 1 if tensor is None else 1 + sum((i + 2) * s for i, s in enumerate(tensor.shape))
        part = _checksum(tensor) if tensor is not None else torch.zeros_like(acc)
        acc = (acc * _WEIGHT + part + shape).remainder(_PRIME)
    return acc


def input_fingerprint(*tensors: torch.Tensor | None) -> str:
    """Hex form of :func:`input_checksum` (one host transfer)."""
    return f"{int(input_checksum(*tensors)):08x}"


def combine_fingerprints(values: Iterable[str | torch.Tensor]) -> str:
    """One fingerprint for a pass from its per-batch fingerprints, in batch order.

    Device checksums are moved to the host in one transfer.
    """
    values = list(values)
    if values and all(isinstance(v, torch.Tensor) for v in values):
        values = [f"{v:08x}" for v in torch.stack(values).tolist()]
    return hashlib.sha1(
        "|".join(str(v) for v in values).encode(), usedforsecurity=False
    ).hexdigest()[:16]


def scoped_fingerprint(value: str, *, world_size: int, n_batches: int) -> str:
    """``value`` tagged with the shard layout and batch count it covers."""
    return f"w{int(world_size)}.b{int(n_batches)}:{value}"


def _scope(value: str) -> str:
    return value.split(":", 1)[0] if ":" in value else ""


def _row_key(row: Mapping[str, Any]) -> tuple[float, bool]:
    heldout = row.get("heldout")
    if isinstance(heldout, str):
        heldout = heldout.strip().lower() == "true"
    return float(row["acceleration_level"]), bool(heldout)


def recorded_fingerprints(csv_path: str | Path) -> dict[tuple[float, bool], str]:
    """The last recorded fingerprint per severity point in a cascading CSV; empty if none."""
    path = Path(csv_path)
    if not path.is_file():
        return {}
    last: dict[tuple[float, bool], str] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            value = row.get(FINGERPRINT_KEY)
            if value:
                last[_row_key(row)] = value
    return last


def _pairs(
    rows: Iterable[Mapping[str, Any]], recorded: Mapping[tuple[float, bool], str]
) -> Iterator[tuple[str, str, str]]:
    for row in rows:
        value, before = row.get(FINGERPRINT_KEY), recorded.get(_row_key(row))
        if value and before and value != before:
            level, heldout = _row_key(row)
            yield f"R={level:g}{' (held out)' if heldout else ''}", before, value


def changed_fingerprints(
    rows: Iterable[Mapping[str, Any]], recorded: Mapping[tuple[float, bool], str]
) -> list[str]:
    """Severity points that scored a different input under the same scope, as readable lines."""
    return [
        f"{point}: {before} -> {value}"
        for point, before, value in _pairs(rows, recorded)
        if _scope(before) == _scope(value)
    ]


def rescoped_fingerprints(
    rows: Iterable[Mapping[str, Any]], recorded: Mapping[tuple[float, bool], str]
) -> list[str]:
    """Severity points whose shard layout or batch count changed, so they cannot be compared."""
    return [
        f"{point}: {_scope(before) or 'unscoped'} -> {_scope(value) or 'unscoped'}"
        for point, before, value in _pairs(rows, recorded)
        if _scope(before) != _scope(value)
    ]

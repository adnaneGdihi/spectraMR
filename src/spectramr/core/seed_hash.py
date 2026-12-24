"""The pure seed derivation: a 63-bit seed from (formula, root seed, stream name, scope)."""

from __future__ import annotations

from spectramr.core.native_extension import extension_for
from spectramr.core.seed_streams import STREAM_SPECS, SeedStream, StreamSpec

_IO = extension_for("spectramr.core.seed_hash derives its seeds in spectramr_io", ("derive_seed",))

SEED_FORMULA = "spectramr-seed/1"  # hashed in spectramr_io: changing it changes every derived seed


def stream_spec(name: str, scope: tuple[int | str, ...]) -> StreamSpec:
    try:
        spec = STREAM_SPECS[SeedStream(name)]
    except ValueError:
        raise ValueError(
            f"unknown seed stream {name!r}; known streams: {sorted(s.value for s in SeedStream)}"
        ) from None
    if len(scope) != len(spec.scope):
        raise ValueError(f"stream {name!r} takes scope {spec.scope}, got {len(scope)} item(s)")
    return spec


def stream_hash(root_seed: int, name: str, items: tuple[int | str, ...]) -> int:
    return _IO.derive_seed(root_seed, name, list(items))


def derive_seed(root_seed: int, name: str, scope: tuple[int | str, ...] = ()) -> int:
    """63-bit seed for stream ``name`` under ``root_seed``; ``name`` must be a declared stream."""
    stream_spec(name, scope)
    return stream_hash(root_seed, name, scope)

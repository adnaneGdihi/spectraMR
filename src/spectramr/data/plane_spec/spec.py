"""``PlaneSpec``: the frozen, versioned, serialised plan the data director hands to Rust.

Canonical form (what a parser must match):

1. UTF-8 JSON, ``ensure_ascii``, keys sorted, separators ``,`` and ``:``, no whitespace.
2. The top-level object has ``plane_spec`` (the integer version, 1) and one key per section:
   ``datasets chain collate loader patches precision rules seeds writers``; no other key.
3. ``None`` is ``null``; tuples, lists and sets (sorted) are arrays; enums are their value;
   paths are POSIX strings; floats are finite and print as their shortest round-trip repr.
4. Dict keys are strings; every section is complete (nothing defaulted on decode).
5. The digest is blake2b (32 bytes, hex) over exactly those bytes; it is not inside them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any

from spectramr.data.plane_spec import build
from spectramr.data.plane_spec.canonical import dumps, loads, plain
from spectramr.data.plane_spec.rules import rule_values
from spectramr.data.plane_spec.validate import plane_spec_digest

VERSION = 1
VERSION_KEY = "plane_spec"


@dataclass(frozen=True)
class PlaneSpec:
    """The plan, one field per section; payloads are canonical JSON data, never mutated. The
    version is :data:`VERSION`, written on encode and checked by Rust on decode."""

    datasets: tuple
    chain: dict
    patches: dict
    collate: dict
    loader: dict
    precision: dict
    seeds: dict
    rules: dict
    writers: tuple

    def __post_init__(self) -> None:
        for f in fields(self):
            object.__setattr__(self, f.name, plain(getattr(self, f.name), f.name))

    def _body(self) -> dict[str, Any]:
        return {VERSION_KEY: VERSION, **{f.name: getattr(self, f.name) for f in fields(self)}}

    def to_bytes(self) -> bytes:
        return dumps(self._body())

    @classmethod
    def from_bytes(cls, data: bytes) -> PlaneSpec:
        """Decode bytes Rust's parser accepts (canonical form, version, every section's keys).

        Only the structure is decided here: a spec Rust does not yet serve still decodes.
        """
        plane_spec_digest(data)
        body = loads(data)
        del body[VERSION_KEY]
        return cls(**body)

    def digest(self) -> str:
        return hashlib.blake2b(self.to_bytes(), digest_size=32).hexdigest()

    def provenance(self) -> dict[str, Any]:
        """What the run stamps: the version, the digest and the rules in clear."""
        return {
            "plane_spec_version": VERSION,
            "plane_spec_digest": self.digest(),
            "plane_rules": dict(self.rules),
        }


def build_plane_spec(
    settings: Any,
    *,
    patch_plan: Any = None,
    records: Any = (),
    chain_steps: Any = None,
    loader_plan: Any = None,
) -> PlaneSpec:
    """The plan of ``settings`` (a ``TrainingSettings``, read, never changed).

    ``patch_plan``, ``chain_steps`` and ``loader_plan`` are the director's when it has them;
    otherwise the owners plan the patch from ``records`` (refusing a twin or ``auto`` arm that has
    neither), walk the chains and resolve this process's loader plan.
    """
    patches = build.patches_section(settings, patch_plan, records)
    return PlaneSpec(
        datasets=build.datasets_section(settings, patches),
        chain=build.chain_section(settings, patches, chain_steps),
        patches=patches,
        collate=build.collate_section(settings, patches),
        loader=build.loader_section(settings, loader_plan),
        precision=build.precision_section(settings),
        seeds=build.seeds_section(settings),
        rules=rule_values(),
        writers=build.writers_section(settings),
    )

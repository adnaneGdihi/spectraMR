"""The applied data split a build recorded, as one typed record (``provenance.json`` ``data_split``).

``DataPipelineDirector`` owns one :class:`SplitProvenance`; its pieces are the values the load
sites, the split guard and the group builders return, set once per build. ``to_json`` is the
only mapping form, and its layout is the flat ``data_split`` object every stored run carries:
the partition's keys sit at the root beside the other stamps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["IndexSplit", "PartitionStamp", "SplitProvenance"]


@dataclass(frozen=True)
class PartitionStamp:
    """The applied train/val/test partition of a manifest route: subject ids, counts, reads.

    ``route`` names the loader route (``config_owned``, ``split_hint``, ``manifest``,
    ``manifest_files``, ``directory``). ``index`` holds one ``spectramr_io.load_index``
    provenance dict per manifest read (source path, manifest and records digests, seed, strategy,
    select, crate version). ``seed`` is the partition seed of a seeded ``random`` partition (the
    crate's subject shuffle), ``None`` for one that draws nothing. The ``unpaired_*`` counts exist
    on the config-owned paired route only. Each is omitted from the JSON when ``None``.
    """

    route: str
    strategy: str
    index: tuple[Mapping[str, Any], ...]
    records: Mapping[str, int]
    subjects: Mapping[str, list[str]]
    unpaired_records: int | None = None
    unpaired_held_out_dropped: int | None = None
    unpaired_in_train: bool | None = None
    seed: int | None = None

    @property
    def manifest_digest(self) -> str | None:
        """The digest of the one manifest read, or ``None`` for a scan or a two-manifest route."""
        digests = [p.get("manifest_digest") for p in self.index]
        return digests[0] if len(digests) == 1 else None

    def to_json(self) -> dict[str, Any]:
        """The stamp's keys in their stored order."""
        out: dict[str, Any] = {
            "route": self.route,
            "strategy": self.strategy,
            "index": [dict(p) for p in self.index],
            "records": self.records,
            "subjects": self.subjects,
        }
        for key in ("unpaired_records", "unpaired_held_out_dropped", "unpaired_in_train", "seed"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        return out


@dataclass(frozen=True)
class IndexSplit:
    """The train/val/test records a manifest route serves and the stamp of how they were made."""

    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    partition: PartitionStamp


#: The stamps after the partition, in the order stored runs carry them.
_STAMPS = (
    "partition_seed",
    "loader_plan",
    "sites",
    "few_shot",
    "site_resolution",
    "split_hashes",
    "groups",
    "group_sampler",
    "declared_not_applied",
    "precision",
    "normalization",
    "noise_gate",
    "coils",
    "reader_cache",
    "dataset_route",
    "plane",
    "synthetic_draws",
    "mixed",
)


@dataclass(frozen=True)
class SplitProvenance:
    """Every split stamp of a data build; a ``None`` field was not recorded on this route.

    ``domains`` maps a multi-domain arm's domain name to that domain's ``split_hashes``.
    """

    domains: Mapping[str, Any] | None = None
    partition: PartitionStamp | None = None
    #: ``SeedPlan.partition_seed(dataset_type)``, the seed the manifest loader's group shuffle drew from;
    #: ``None`` on a route whose build does not partition through the manifest loader.
    partition_seed: int | None = None
    sites: Mapping[str, Any] | None = None
    few_shot: Mapping[str, Any] | None = None
    #: The seed root a generated route's items hash under (``split_families.RUN_SEEDED``).
    synthetic_draws: Mapping[str, Any] | None = None
    site_resolution: Mapping[str, Any] | None = None
    split_hashes: Mapping[str, Any] | None = None
    groups: Mapping[str, Any] | None = None
    group_sampler: Mapping[str, Any] | None = None
    declared_not_applied: Mapping[str, Any] | None = None
    loader_plan: Mapping[str, Any] | None = None
    precision: Mapping[str, Any] | None = None
    normalization: Mapping[str, Any] | None = None
    noise_gate: Mapping[str, Any] | None = None
    coils: Mapping[str, Any] | None = None
    reader_cache: Mapping[str, Any] | None = None
    dataset_route: Mapping[str, Any] | None = None
    #: The plane build's spec digest, patch resolution and loader mapping (every build).
    plane: Mapping[str, Any] | None = None
    #: A run of two training sources (``data.mixed``, ``item_mix``): counts and their own stamps.
    mixed: Mapping[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        """The flat ``data_split`` object: ``domains``, the partition keys, then each stamp.

        Cost: host-side, once per run.
        """
        out: dict[str, Any] = {}
        if self.domains is not None:
            out["domains"] = self.domains
        if self.partition is not None:
            out.update(self.partition.to_json())
        for key in _STAMPS:
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        return out

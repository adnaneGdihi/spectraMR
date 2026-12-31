"""3 T NIfTI volumes in, 64 mT-like volumes out: the one entry point of the low-field converter.

Every person is converted into training pairs (``lq`` SIMULATED 64 mT, ``hq`` its 3 T image on the
same grid) with a manifest v1 that ``data.source.paired_manifest_path`` reads, and one
``provenance.json`` that says what was fitted, on how many people and what was drawn.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.nifti_export import VoxelGeometry
from spectramr.data.readers import read
from spectramr.data.synthetic_pairs import SyntheticPair, write_synthetic_pairs
from spectramr.infrastructure.physics.low_field.convert import (
    HighFieldInputs,
    LowFieldOptions,
    convert_to_low_field,
)
from spectramr.infrastructure.physics.low_field.protocols import LowFieldProtocol

__all__ = [
    "MANIFEST",
    "Person",
    "head_grid",
    "read_people",
    "read_person",
    "read_volume",
    "write_low_field_pairs",
]

MANIFEST = "low_field_pairs.json"
_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Person:
    """Where one person's prepared 3 T volumes are, and the split side all of them go to."""

    name: str
    t1w: Path
    t2w: Path
    labels: Path
    split: str = "train"

    def __post_init__(self) -> None:
        if self.split not in _SPLITS:
            raise ValueError(f"{self.name}: split must be one of {_SPLITS}; got {self.split!r}")


def read_people(path: Path) -> list[Person]:
    """The people of a JSON list with ``name``, ``t1w``, ``t2w``, ``labels`` and ``split``."""
    return [
        Person(r["name"], Path(r["t1w"]), Path(r["t2w"]), Path(r["labels"]), r["split"])
        for r in json.loads(path.read_text())
    ]


def read_volume(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """A 3-D NIfTI volume in its own voxel order, and its RAS affine."""
    record = read(path)
    if record.array.ndim != 3:
        raise ValueError(f"{path}: expected a 3-D volume, got {tuple(record.array.shape)}")
    return record.array, torch.as_tensor(record.attrs["affine"], dtype=torch.float64)


def read_person(person: Person, device: torch.device) -> HighFieldInputs:
    """The person's volumes on ``device``; raises when T1w and T2w are not on one grid."""
    (t1, a1), (t2, a2), (labels, a3) = (
        read_volume(p) for p in (person.t1w, person.t2w, person.labels)
    )
    if t1.shape != t2.shape or not torch.allclose(a1, a2, atol=1e-3):
        raise ValueError(f"{person.name}: T1w and T2w must be registered onto one grid")
    return HighFieldInputs(
        t1.float().to(device),
        t2.float().to(device),
        a1.to(device),
        labels.to(device),
        a3.to(device),
    )


def head_grid(inputs: HighFieldInputs, protocol: LowFieldProtocol) -> torch.Tensor:
    """Affine of the protocol's axial grid ``(slice, row, column)`` around the labelled brain."""
    s, r, c = protocol.shape
    affine = torch.from_numpy(
        VoxelGeometry(*protocol.spacing_mm, s, r, c, True, "low_field").affine()
    )
    inside = inputs.labels > 0
    middle = []
    for axis in range(3):
        hit = inside.any(dim=tuple(k for k in range(3) if k != axis)).nonzero()
        middle.append((hit[0, 0] + hit[-1, 0]) / 2.0)
    index = torch.stack(middle).to(inputs.labels_affine)
    centre = inputs.labels_affine[:3, :3] @ index + inputs.labels_affine[:3, 3]
    affine[:3, 3] += centre.cpu()
    return affine.to(inputs.affine.device)


def write_low_field_pairs(
    people: Sequence[Person],
    protocol: LowFieldProtocol,
    contrasts: Sequence[str],
    out: Path,
    *,
    options: LowFieldOptions,
    seed: int,
    device: torch.device,
    draws: int = 1,
    learned: Mapping[str, Any] | None = None,
) -> Path:
    """Convert every person, ``draws`` times per contrast, and return the manifest of the pairs.

    Each volume has its own seed, from the ``ulf_corpus`` stream of ``seed`` and the pair's name.
    ``learned`` maps a contrast to the step of the chosen converter
    (``infrastructure.training.low_field_converters``); a person it was trained on raises.
    """
    if draws < 1:
        raise ValueError(f"draws must be >= 1; got {draws}")
    if draws > 1 and options.noise_scale == 0.0 and options.displacement != "random":
        raise ValueError("draws > 1 repeats one volume: nothing random is on")
    names = [p.name for p in people]
    if len(set(names)) != len(names):
        raise ValueError("two people share a name")
    for contrast in contrasts:
        protocol.contrast(contrast)  # an unknown one is refused before any volume is made
    if learned is not None:
        if set(learned) != set(contrasts):
            raise ValueError(
                f"converter steps for {sorted(learned)}, contrasts {sorted(contrasts)}"
            )
        for step in learned.values():
            step.refuse_people(names, use="used")
    plan = SeedPlan(master=seed, split=seed)
    stamped: dict[str, Any] = {}

    def pairs() -> Iterator[SyntheticPair]:
        for person in people:
            inputs = read_person(person, device)
            affine = head_grid(inputs, protocol)
            for contrast in contrasts:
                for draw in range(draws):
                    stem = f"{person.name}_{contrast}_{draw:02d}"
                    begin = time.perf_counter()
                    made = convert_to_low_field(
                        inputs, protocol, contrast, affine, options=options,
                        seed=plan.stream(SeedStream.ULF_CORPUS.value, stem),
                        learned=None if learned is None else learned[contrast],
                    )  # fmt: skip
                    low, target = made["low_field"].cpu(), made["target"].cpu()
                    stamped[stem] = made["provenance"] | {
                        "subject_id": person.name,
                        "grid_affine": affine.cpu().tolist(),
                        "seconds": round(time.perf_counter() - begin, 3),
                    }
                    yield SyntheticPair(
                        stem=stem, subject_id=person.name, degraded=low, clean=target,
                        spacing_mm=protocol.spacing_mm, contrast=f"{contrast}_{1000 * protocol.field_t:g}mT_simulated",
                        target_contrast=f"{contrast}_3T", split=person.split, source="low_field",
                    )  # fmt: skip

    manifest = write_synthetic_pairs(pairs(), out, MANIFEST)
    record = {"status": "SIMULATED", "seed": seed, "draws": draws, "device": device.type}
    (out / "provenance.json").write_text(json.dumps(record | {"volumes": stamped}, indent=1) + "\n")
    return manifest

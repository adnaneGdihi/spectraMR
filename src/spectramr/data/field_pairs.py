"""Real 3 T -> 64 mT training pairs: a person's 3 T image on the grid of the 64 mT scan, and the scan.

The mirror of ``low_field_volumes`` (which simulates the low-field side): nothing here is simulated.
``partners`` breaks the pairing for an unpaired model: every 3 T image is then written beside the
scan of another person, and the record says so.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.low_field_volumes import (
    Person,
    head_grid,
    read_person,
    read_volume,
)
from spectramr.data.synthetic_pairs import SyntheticPair, write_synthetic_pairs
from spectramr.infrastructure.physics.low_field.convert import HighFieldInputs, low_field_features
from spectramr.infrastructure.physics.low_field.displacement import random_cubic
from spectramr.infrastructure.physics.low_field.protocols import FEATURES, LowFieldProtocol
from spectramr.infrastructure.physics.low_field.sampling import half_fov_mm

__all__ = ["MANIFEST", "Scan", "high_field_on_scan", "read_scan", "write_field_pairs"]

MANIFEST = "field_pairs.json"
HIGH_FIELD_T = 3.0
DISTORTIONS = ("none", "fitted", "random")


@dataclass(frozen=True)
class Scan:
    """One 64 mT scan and the rigid map from its RAS mm to the 3 T scan's (identity: aligned)."""

    person: str
    contrast: str
    path: Path
    pose: tuple[tuple[float, ...], ...] | None = None


def read_scan(path: Path, protocol: LowFieldProtocol) -> tuple[torch.Tensor, torch.Tensor]:
    """The scan ``[S, H, W]`` over its mean, in the directions of ``head_grid``, and its affine."""
    volume, affine = read_volume(path)
    order = affine[:3, :3].abs().argmax(dim=0).tolist()
    if sorted(order) != [0, 1, 2]:
        raise ValueError(f"{path}: oblique grid, no axis order")
    # (slice, row, column) runs along (z, y, x), the axes of the converter's own grid.
    axes = [order.index(a) for a in (2, 1, 0)]
    volume, affine = volume.permute(axes).float(), affine[:, [*axes, 3]].clone()
    if tuple(volume.shape) != protocol.shape:
        raise ValueError(
            f"{path}: grid {tuple(volume.shape)}, {protocol.name} has {protocol.shape}"
        )
    # Rows run front to back, as head_grid's: an unpaired set mixes images of both grids.
    for axis, (row, sign) in enumerate(((2, 1.0), (1, -1.0), (0, 1.0))):
        if affine[row, axis] * sign < 0:
            volume = volume.flip(axis)
            affine[:3, 3] += affine[:3, axis] * (volume.shape[axis] - 1)
            affine[:3, axis] *= -1.0
    return volume / volume.mean(), affine


def high_field_on_scan(
    inputs: HighFieldInputs,
    protocol: LowFieldProtocol,
    contrast: str,
    affine: torch.Tensor,
    *,
    distortion: str,
    pose: torch.Tensor | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """The 3 T image of ``contrast`` averaged onto the scan's voxels, ``[S, H, W]``."""
    if distortion not in DISTORTIONS:
        raise ValueError(f"distortion must be one of {DISTORTIONS}; got {distortion!r}")
    d = None
    if distortion == "fitted":
        fitted = protocol.contrast(contrast).measured_displacement()
        d = torch.tensor(fitted, dtype=torch.float64)
    elif distortion == "random":
        d = random_cubic(2.0, tuple(half_fov_mm(affine, protocol.shape).tolist()), seed)
    x = low_field_features(inputs, affine, protocol.shape, displacement=d, pose=pose)
    return x[FEATURES.index(contrast.lower())]


def write_field_pairs(
    people: Sequence[Person],
    scans: Sequence[Scan],
    protocol: LowFieldProtocol,
    out: Path,
    *,
    distortion: str,
    seed: int,
    device: torch.device,
    partners: Mapping[str, Sequence[str]] | None = None,
) -> Path:
    """Write ``lq/`` (3 T image, the input) and ``hq/`` (64 mT scan) and return the manifest.

    A scan is paired with its own person. ``partners`` maps a scan's person to the people whose
    3 T images are written beside it instead; a person among their own partners raises.
    """
    known = {p.name: p for p in people}
    plan = SeedPlan(master=seed, split=seed)
    stamped: dict[str, Any] = {}
    cache: dict[str, HighFieldInputs] = {}

    def pairs() -> Iterator[SyntheticPair]:
        for scan in scans:
            volume, affine = read_scan(scan.path, protocol)
            others = [scan.person] if partners is None else list(partners[scan.person])
            if partners is not None and scan.person in others:
                raise ValueError(f"{scan.person} is among their own partners: that is a pair")
            for draw, name in enumerate(others):
                if name not in cache:
                    cache.clear()
                    cache[name] = read_person(known[name], device)
                own = name == scan.person
                stem = f"{name}_{scan.person}_{scan.contrast}_{draw:02d}"
                pose = None if scan.pose is None or not own else torch.tensor(scan.pose)
                # Another person's head lies elsewhere: their own head-centred grid is used.
                grid = affine.to(device) if own else head_grid(cache[name], protocol)
                high = high_field_on_scan(
                    cache[name], protocol, scan.contrast, grid, pose=pose,
                    distortion=distortion if own else "random",
                    seed=plan.stream(SeedStream.ULF_CORPUS.value, stem),
                )  # fmt: skip
                stamped[stem] = {"high_field": name, "low_field": scan.person, "paired": own}
                yield SyntheticPair(
                    stem=stem, subject_id=name, degraded=high.cpu(), clean=volume,
                    spacing_mm=protocol.spacing_mm, contrast=f"{scan.contrast}_3T",
                    target_contrast=f"{scan.contrast}_{1000 * protocol.field_t:g}mT", split=known[name].split,
                    source="field_pairs", field_strength=HIGH_FIELD_T,
                )  # fmt: skip

    manifest = write_synthetic_pairs(pairs(), out, MANIFEST)
    record = {"protocol": protocol.name, "distortion": distortion, "seed": seed, "pairs": stamped}
    (out / "provenance.json").write_text(json.dumps(record, indent=1) + "\n")
    return manifest

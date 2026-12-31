"""The one loader of frozen weights used inside a data chain, a simulator or a policy.

``load_frozen`` loads one checkpoint part exactly, freezes it, and returns what a run stamps: the
file, its sha256 and whom it was trained on. The people stand in a sidecar beside the checkpoint
(``write_training_record``) as hashed ids; using the weights on one of them raises. A hash of a
short id can be guessed from the list of ids: it keeps names out of a file, it does not hide them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.calibration.residual_calibration import checkpoint_sha256
from spectramr.infrastructure.checkpointing.ref import resolve
from spectramr.infrastructure.checkpointing.restore import weights

__all__ = [
    "TRAINING_PEOPLE", "FrozenWeights", "TrainingPeopleOverlapError", "load_frozen", "person_id",
    "record_path", "write_training_record",
]  # fmt: skip

#: ``record``: the sidecar must exist. ``unknown``: no record is claimed, and that is stamped.
TRAINING_PEOPLE = ("record", "unknown")
_SUFFIX = ".training_people.json"


class TrainingPeopleOverlapError(ValueError):
    """Frozen weights were about to be used on, or scored with, someone they were trained on."""


def person_id(dataset: str, person: str) -> str:
    """Hashed id of ``person`` (a BIDS ``sub-`` prefix is dropped) within ``dataset``."""
    text = f"{dataset}:{person.removeprefix('sub-')}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def record_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.name + _SUFFIX)


def write_training_record(
    checkpoint: Path, dataset: str, people: Iterable[str], **about: str
) -> Path:
    """Write who ``checkpoint`` was trained on beside it, bound to the file by its sha256.

    ``about`` says what the weights are for (a converter's contrast and protocol, say).
    """
    ids = sorted({person_id(dataset, p) for p in people})
    if not ids:
        raise ValueError("a training record needs at least one person")
    body = {"sha256": checkpoint_sha256(checkpoint), "dataset": dataset, "people": ids}
    body["about"] = about
    path = record_path(checkpoint)
    path.write_text(json.dumps(body, indent=1) + "\n")
    return path


@dataclass(frozen=True)
class FrozenWeights:
    """What was loaded. ``people`` is ``None`` when the training people are unknown."""

    source: str
    part: str
    sha256: str
    dataset: str | None
    people: frozenset[str] | None
    #: What the record says the weights are for; empty without a record.
    about: Mapping[str, str] = field(default_factory=dict)

    def refuse_people(self, people: Iterable[str], *, use: str) -> None:
        """Raise when one of ``people`` (their plain ids) was in the training set."""
        if self.people is None:
            return
        hit = [p for p in people if person_id(str(self.dataset), str(p)) in self.people]
        if hit:
            raise TrainingPeopleOverlapError(
                f"{Path(self.source).name} was trained on {len(hit)} of the people it is to be "
                f"{use} on ({hit[:3]}): leave them out, or use weights trained without them"
            )

    def stamp(self) -> dict[str, Any]:
        known = self.people is not None
        return {
            "checkpoint": self.source, "part": self.part, "sha256": self.sha256,
            "training_dataset": self.dataset,
            "training_people": sorted(self.people) if known else "unknown",
            "about": dict(self.about),
        }  # fmt: skip


def _training_record(path: Path, sha256: str) -> dict[str, Any]:
    sidecar = record_path(path)
    if not sidecar.is_file():
        raise FileNotFoundError(
            f"{path.name} has no record of its training people ({sidecar.name}); write one with "
            "write_training_record, or declare training_people: unknown"
        )
    body = json.loads(sidecar.read_text())
    if body["sha256"] != sha256:
        raise ValueError(f"{sidecar.name} belongs to other weights than {path.name}")
    return {
        "dataset": str(body["dataset"]),
        "people": frozenset(body["people"]),
        "about": dict(body.get("about", {})),
    }


def load_frozen(
    module: nn.Module,
    checkpoint: Path,
    part: str,
    device: torch.device,
    *,
    training_people: str,
    sha256: str | None = None,
    about: Mapping[str, str | None] | None = None,
) -> FrozenWeights:
    """Load ``part`` of ``checkpoint`` (a file, or a run directory's best) exactly; freeze.

    ``sha256``, when given, must be the file's, and no entry of ``about`` may contradict the record.
    """
    if training_people not in TRAINING_PEOPLE:
        raise ValueError(f"training_people must be in {TRAINING_PEOPLE}; got {training_people!r}")
    ref: Any = {"run_dir": checkpoint, "select": "best"} if checkpoint.is_dir() else checkpoint
    path = resolve(ref)
    actual = checkpoint_sha256(path)
    if sha256 is not None and sha256 != actual:
        raise ValueError(f"{path.name} has sha256 {actual}, the config declares {sha256}")
    record: dict[str, Any] = {"dataset": None, "people": None}
    if training_people == "record":
        record = _training_record(path, actual)
        for key, recorded in record["about"].items():
            declared = (about or {}).get(key)
            if declared is not None and declared != recorded:
                raise ValueError(
                    f"{path.name} was trained as {key} {recorded!r}, the config declares {declared!r}"
                )
    report = weights(path, part, module, policy="exact")
    module.to(device).eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return FrozenWeights(str(report.source), part, actual, **record)

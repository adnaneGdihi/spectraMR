"""The objects a session is fitted with: the maps its file holds, or those a scan world model proposes."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.data.builders.session_files import session_inference_loader
from spectramr.data.scan_slice import SliceOfScans, read_scan_slice
from spectramr.data.session_slots import session_slots, vector_values
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.scan_world_candidates import (
    Candidate,
    scan_world_candidates,
)
from spectramr.infrastructure.physics.differentiable_scan import NotPlayableError
from spectramr.infrastructure.physics.scan_axes import as_rows
from spectramr.infrastructure.validation.inference_settings import (
    resolve_inference_settings,
    scored_part,
)
from spectramr.pipelines.infer_model import load_checked

logger = logging.getLogger(__name__)

__all__ = ["Proposer", "proposed_slices"]

#: What a proposal of the settings may change; voxel, field and noise stay those of the file.
_PROPOSED = ("TR_ms", "TE_ms", "TI_ms", "FA_deg", "b_s_per_mm2", "echo_train")


@dataclass(frozen=True)
class Proposer:
    """``checkpoint`` of a scan world model. ``draws``: 0 takes the settings of the file; else that many
    draws of the settings the model reads off the images, by ``seed``."""

    checkpoint: Path
    draws: int = 0
    seed: int = 0

    def __call__(
        self, path: Path, index: int, device: torch.device
    ) -> tuple[list[Candidate], list[str]]:
        """The candidates for one slice, and the names of the scans in the order of their settings."""
        config, _ = resolve_inference_settings(None, self.checkpoint)
        if getattr(config.training, "scan_world", None) is None:
            raise ConfigurationError(f"{self.checkpoint} is not of an arm with training.scan_world")
        model, _ = load_checked(config, Path(self.checkpoint), device, part=scored_part(config))
        loader = session_inference_loader(config.data, [path], allow_missing=True)
        batch = loader.collate_fn([loader.dataset[index]])
        file = loader.dataset.files[0]
        slots = session_slots(config.data).match(file)
        names = [name or slot.protocol for slot, name in slots]
        return scan_world_candidates(
            model.eval(), batch, device, draws=self.draws, seed=self.seed
        ), names


def _proposed(settings: torch.Tensor, names: list[str]) -> dict[str, dict[str, float]]:
    """The proposed settings by scan."""
    read = zip(names, map(vector_values, settings), strict=True)
    return {name: {k: row[k] for k in _PROPOSED} for name, row in read}


def proposed_slices(
    path: Path, index: int, sequences: Mapping[str, Path], proposer: Proposer | None,
    device: torch.device, **options: Any,
) -> Iterator[tuple[SliceOfScans | None, dict[str, Any]]]:  # fmt: skip
    """Each object to fit with what is said of it. None in place of the slice: no sequence plays the
    proposed settings, for the reason given."""
    if proposer is None:
        yield (
            read_scan_slice(path, index, sequences, device=device, **options),
            {"object": "session file"},
        )
        return
    candidates, names = proposer(path, index, device)
    estimated = None
    for i, one in enumerate(candidates):
        note: dict[str, Any] = {
            "object": f"scan world model, proposal {i}",
            "chemical_shift": "not proposed: fat is taken for a field error",
        }
        settings = None
        if one.settings is not None:
            note["settings"] = _proposed(one.settings, names)
            # The family the file states does not hold for other settings.
            settings = {n: {"family": None, **row} for n, row in note["settings"].items()}
        try:
            held = read_scan_slice(
                path, index, sequences, device=device, maps=one.maps, settings=settings,
                estimated=estimated, **options,
            )
        except NotPlayableError as exc:
            if settings is None:
                raise
            logger.warning("proposal %d is left out: %s", i, exc)
            yield None, note | {"left_out": str(exc)}
        else:
            estimated = as_rows(held.body.coils, held.lines)
            yield held, note

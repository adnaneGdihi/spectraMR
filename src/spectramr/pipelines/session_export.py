"""``spectramr session-export``: the validation sessions of an arm as session files."""

from __future__ import annotations

from pathlib import Path

import torch

from spectramr.config.schemas.enums import SplitRole
from spectramr.config.settings import TrainingSettings
from spectramr.data.session_export import export_dataset
from spectramr.data.session_slots import session_slots
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector

__all__ = ["export_sessions"]


def export_sessions(config: TrainingSettings, output: Path, limit: int | None = None) -> list[Path]:
    """Write the first ``limit`` sessions of the arm's validation loader; None: all of them."""
    session_slots(config.data)  # refuses an arm without sessions before anything is simulated
    director = DataPipelineDirector(config, torch.device("cpu"))
    _, loader = director.build_dataloaders(
        split_role=SplitRole.TRAINING,
        val_only=True,
        num_workers=0,
        persistent_workers=False,
        val_batch_size=1,
    )
    return export_dataset(loader.dataset, config.data.scanner_twin, output, limit)

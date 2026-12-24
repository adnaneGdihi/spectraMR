"""The masked input of one meta-learning item as a Rust stage (``transforms::project::meta_task``);
owner: ``MetaLearningDataset._fetch_and_process_batch``.

Reads the first of ``hr``, ``target``, ``kspace`` and writes ``task_input`` (its linear-mask
zero-filled magnitude at ``acceleration``, or a copy when None) and ``task_target`` (a copy).
Masks the image's (H, W) axes; the owner's (W, D) of a 4-D image is a defect not followed.
"""

from __future__ import annotations

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform


class MetaTaskUndersample(NativeStage, Transform):
    _plane_stage = "MetaTaskUndersample"

    def __init__(self, acceleration: float | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        native.plane_project_check("MetaTaskUndersample", {"acceleration": acceleration})
        self.acceleration = None if acceleration is None else float(acceleration)

"""``CoilWhitening`` as a Rust stage (``transforms::project::whiten``); the record and the basis are
``stage_common``'s, shared with the owner.

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. The
committed M4Raw covariance is read once here, as the owner reads it, and handed to the stage.
:meth:`applied_record` states the declaration (and the committed basis); the owner adds its last
in-process apply's observation, which a stage does not write back to the transform.
"""

from __future__ import annotations

import torch

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import NON_COIL_KEYS
from spectramr.data.stage_common import stage_records
from spectramr.data.stage_common.whitening_basis import _Basis
from spectramr.infrastructure.physics.m4raw_noise import (
    M4RAW_DATASET_TYPES,
    single_repetition_covariance,
)


@register_transform(
    "coil_whitening",
    randomness="none",
    placement="coil_whiten",
    produces=("coil_whitening_record", "coil_unwhitener"),
    modifies=(
        "input",
        "target",
        "kspace",
        "sensitivity_complex",
        "sensitivity",
        "noise_covariance",
    ),
)
class CoilWhitening(NativeStage, Transform):
    _plane_stage = "CoilWhitening"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(self, *, source: str = "committed", dataset_type: str | None = None) -> None:
        super().__init__()
        native.plane_project_check(
            "CoilWhitening",
            {"source": source, "dataset_type": dataset_type, "m4raw": sorted(M4RAW_DATASET_TYPES)},
        )
        self.source = source
        self.dataset_type = dataset_type
        self._committed_cov = None
        self._committed = None
        self._record: dict[str, str] = {}
        if source == "committed":
            self._committed_cov = single_repetition_covariance(dtype=torch.complex128)
            self._committed = _Basis(self._committed_cov)

    def _plane_options(self) -> dict[str, object]:
        cov = self._committed_cov
        return {
            "source": self.source,
            "committed_cov": None
            if cov is None
            else torch.view_as_real(cov).reshape(-1).numpy(),
            "non_coil": tuple(self._non_coil_keys),
        }

    applied_record = stage_records.coil_whitening_record

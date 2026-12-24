"""``SVDCoilCompressionOnInput`` as a Rust stage (``transforms::project::compress``).

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. A
virtual coil is defined up to a unit factor: the stage's equals the owner's up to one phase
(``svd``) or sign (``eigh``) per virtual coil and slice. The stage stamps what a sample got (the
image the basis was fitted on, physical coils, identity) on it under ``coil_compression``, on the
CPU and on the device alike; :meth:`applied_record` states the declaration.
"""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import NON_COIL_KEYS
from spectramr.data.subject_keys import COIL_COMPRESSION_KEY


@register_transform(
    "svd_coil_compression",
    randomness="none",
    placement="declared",
    produces=("coil_compression",),
    requires=(),
)
class SVDCoilCompressionOnInput(NativeStage, Transform):
    _plane_stage = "SVDCoilCompressionOnInput"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(
        self,
        num_virtual_coils: int = 1,
        calibration_lines: int | None = None,
        basis_solver: str = "svd",
    ) -> None:
        super().__init__()
        native.plane_project_check(
            "SVDCoilCompressionOnInput",
            {
                "num_virtual_coils": num_virtual_coils,
                "calibration_lines": calibration_lines,
                "basis_solver": basis_solver,
            },
        )
        self.basis_solver = basis_solver
        self.num_virtual_coils = int(num_virtual_coils)
        self.calibration_lines = None if calibration_lines is None else int(calibration_lines)

    def _plane_options(self) -> dict[str, object]:
        return {
            "num_virtual_coils": self.num_virtual_coils,
            "calibration_lines": self.calibration_lines,
            "basis_solver": self.basis_solver,
            "non_coil": tuple(self._non_coil_keys),
            "observed": True,
        }

    def applied_record(self) -> dict[str, str]:
        """The declaration; what each sample got is its own stamp."""
        return {
            "method": "svd",
            "applied": "per_sample",
            "per_sample_key": COIL_COMPRESSION_KEY,
            "num_virtual_coils": str(self.num_virtual_coils),
            "calibration_lines": "full_fov"
            if self.calibration_lines is None
            else str(self.calibration_lines),
            "basis_solver": self.basis_solver,
        }

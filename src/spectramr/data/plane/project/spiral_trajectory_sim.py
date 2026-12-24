"""``MRFSpiralTrajectorySimulation`` as a Rust stage (``transforms::project::mrf_spiral``); ``stage_common.spiral_rotation`` gives the window
here. The owner's Toeplitz ``A^H D A`` is the forward then the weighted adjoint of
``kernels::nufft``, with the Pipe DCF and the flat-image scale computed the owner's way, so the
image agrees within a named tolerance, not bitwise. Knob errors are the owner's; the stage needs no
``torchkbnufft``."""

from __future__ import annotations

import math
from typing import Any, Final

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.stage_constants import ROTATION_SCHEDULES
from spectramr.data.stage_common.spiral_rotation import rotation_angles
from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch


@register_transform(
    "mrf_spiral_trajectory_sim",
    randomness="none",
    placement="declared",
    modifies=("input",),
)
class MRFSpiralTrajectorySimulation(NativeStage, Transform):
    _plane_stage = "MRFSpiralTrajectorySimulation"
    TAKES_NUFFT_BACKEND: Final = True  # the chain injects data.nufft_backend; the shell never lists it

    RUN_BLOCK_KWARGS: Final[dict[str, tuple[str, str]]] = {
        "schedule": ("mrf", "spiral_rotation_schedule"),
        "n_timepoints": ("mrf", "n_timepoints"),
        "seed": ("run", "seed"),
    }

    def __init__(
        self,
        *,
        schedule: str,
        n_timepoints: int,
        seed: int,
        frames_per_input: int,
        n_interleaves: int = 48,
        dcf_iterations: int = 10,
        **kwargs: Any,
    ) -> None:
        # Not a named option: the Rust shell lists its options, and kernels::nufft runs regardless.
        self.nufft_backend = kwargs.pop("nufft_backend", nufft_dispatch.DEFAULT)
        nufft_dispatch.check(self.nufft_backend)
        super().__init__(**kwargs)
        # The owner's checks and messages (its constructor also requires its NUFFT backend).
        if schedule not in ROTATION_SCHEDULES:
            raise ValueError(f"schedule={schedule!r} is not one of {ROTATION_SCHEDULES}.")
        if n_timepoints is None or int(n_timepoints) < 1:
            raise ValueError(f"mrf.n_timepoints must be a positive int, got {n_timepoints!r}.")
        if seed is None:
            raise ValueError("run.seed is required to fix the spiral rotation schedule.")
        if not 1 <= int(frames_per_input) <= int(n_timepoints):
            raise ValueError(
                f"frames_per_input={frames_per_input} must lie in [1, n_timepoints={n_timepoints}]."
            )
        if int(n_interleaves) < 1 or int(dcf_iterations) < 1:
            raise ValueError("n_interleaves and dcf_iterations must be positive.")
        self.schedule = schedule
        self.n_timepoints = int(n_timepoints)
        self.seed = int(seed)
        self.frames_per_input = int(frames_per_input)
        self.n_interleaves = int(n_interleaves)
        self.dcf_iterations = int(dcf_iterations)
        self.args_names = (
            "schedule",
            "n_timepoints",
            "seed",
            "frames_per_input",
            "n_interleaves",
            "dcf_iterations",
        )
        angles = rotation_angles(schedule, self.n_timepoints, self.n_interleaves, self.seed)
        self.window_angles = angles[: self.frames_per_input]
        self._native_core = native.MRFSpiralCore(
            self.window_angles.tolist(), self.n_interleaves, self.dcf_iterations
        )

    def _plane_options(self) -> dict[str, object]:
        return {"windows": self._native_core}

    def applied_record(self) -> dict[str, Any]:
        """The owner's record; the turns are its formula, listed for no size until one is asked."""
        n = self.frames_per_input
        return {
            "schedule": self.schedule,
            "window": [0, n],
            "first_angles_deg": [round(math.degrees(float(a)), 4) for a in self.window_angles[:8]],
            "nominal_acceleration": self.n_interleaves / n,
            "num_turns_by_size": {},
            "nufft_backend": {"declared": self.nufft_backend, "applied": "native"},
        }

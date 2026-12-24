"""``ResolutionDegradation`` as a Rust stage (``transforms::project::resolution``).

The low-pass agrees with the owner's FFTs to rounding; the slice profile is the plane's
``SliceProfileTransform`` stage. The fraction and thickness are drawn from the stage's stream in
the active ``draw_scope`` (the owner: a generator keyed by ``file_id``), equal in distribution only;
the owner's indices replay as ``ResolutionDegradation.indices`` for parity.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform

__all__ = ["STAMP_KEY", "ResolutionDegradation"]

STAMP_KEY = "resolution_degradation_record"


@register_transform(
    "resolution_degradation",
    randomness="train_only",
    placement="declared",
    produces=("resolution_degradation_record",),
    modifies=("input",),
)
class ResolutionDegradation(NativeStage, Transform):
    _plane_stage = "ResolutionDegradation"

    def __init__(
        self,
        fractions: Sequence[float],
        slice_thickness_mm_choices: Sequence[float] = (),
        profile: str = "sinc_gauss",
        keys: Sequence[str] = ("input",),
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check("ResolutionDegradation", {"fractions": fractions})
        self.fractions = tuple(float(f) for f in fractions)
        self.thicknesses = tuple(float(t) for t in slice_thickness_mm_choices)
        self.keys = tuple(keys)
        self.run_seed = run_seed
        self.profile = profile
        for t in self.thicknesses:
            native.plane_project_check(
                "SliceProfileTransform",
                {"profile": profile, "slice_thickness_mm": t, "kernel_length": 21},
            )

    def applied_record(self) -> dict[str, object]:
        """Declaration stamped into snapshot provenance."""
        return {
            "fractions": list(self.fractions),
            "slice_thickness_mm_choices": list(self.thicknesses),
            "profile": self.profile,
            "keys": list(self.keys),
            "run_seed": self.run_seed,
        }

    def _plane_templates(self) -> dict:
        from spectramr.data.plane.project.slice_profile import SliceProfileTransform

        out = super()._plane_templates()
        if self.thicknesses:
            twin = SliceProfileTransform(
                self.profile, self.thicknesses[0], decimate=False, keys=self.keys
            )
            out |= self._plane_twins(twin)
        return out

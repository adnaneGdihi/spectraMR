"""``PhysicsInformedMasking`` as a Rust stage (``transforms::project::physics_mask``).

The constructor resolves ``sampling_pattern`` and ``mask_direction`` through the owner's own
resolvers (the pattern aliases live in ``SamplingPatternRegistry``), so their refusals are the
owner's. ``LoaderMaskCore`` then validates the resolved knobs in Rust and holds the one per-shape
mask cache, as the owner's ``_mask_cache``. The mask is fixed per shape with the owner's band and
budget; its outer draws come from a Philox stream of seed ``line_mask + n_lines`` instead of
torch's generator of that seed, equal in distribution only. ``equispaced`` draws nothing and is
cut to each item's acquired lines, so its mask and realised acceleration are per item.
"""

from __future__ import annotations

from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
from spectramr.core.seed_lookup import fixed_seed
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common import stage_records
from spectramr.data.stage_common.loader_mask import _resolve_loader_pattern
from spectramr.infrastructure.physics.line_axis import line_axis_for


class PhysicsInformedMasking(NativeStage, Transform):
    _plane_stage = "PhysicsInformedMasking"

    def __init__(
        self,
        acceleration=4,
        center_fraction=0.08,
        validate_shapes=True,
        mask_direction: str | None = None,
        phase_encode_axis: int | None = None,
        sampling_pattern: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.mask_direction = mask_direction
        self.phase_encode_axis = phase_encode_axis
        self.sampling_pattern = sampling_pattern
        self._pattern = _resolve_loader_pattern(sampling_pattern)
        self._line_mask_seed = fixed_seed("line_mask")
        self.args_names = [
            "acceleration",
            "center_fraction",
            "mask_direction",
            "phase_encode_axis",
            "sampling_pattern",
        ]
        self.validate_shapes = validate_shapes
        if mask_direction is None and loader_masks_lines(acceleration):
            raise ValueError(
                f"PhysicsInformedMasking at acceleration={acceleration} needs mask_direction: "
                "unset, the lines took the first spatial axis, which is the readout on M4Raw. "
                "Declare undersampling.mask_direction ('phase' with data.acquisition, or 'y'/'x')."
            )
        self.line_axis = (
            "y" if mask_direction is None else line_axis_for(mask_direction, phase_encode_axis)
        )
        self._native_mask = native.LoaderMaskCore(
            float(acceleration),
            float(center_fraction),
            self.line_axis,
            self._pattern,
            int(self._line_mask_seed),
        )

    def _plane_options(self) -> dict[str, object]:
        return {"mask": self._native_mask}

    # The shared record reads only attributes this shell carries, ``_sle_shots`` from the cache.
    applied_record = stage_records.masking_record

    def realised_acceleration(self, width: int, height: int) -> float:
        return self._native_mask.realised(width, height)

    @property
    def _sle_shots(self) -> dict[tuple[int, int], int]:
        return dict(self._native_mask.shots())

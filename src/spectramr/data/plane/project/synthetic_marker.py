"""``SyntheticMarkerTransform`` as a Rust stage (``transforms::project::marker``). The constructor checks are the owner's; dot centres come
from a Philox stream keyed as the owner's generator, equal to its draws in distribution only."""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform


@register_transform(
    "synthetic_marker",
    randomness="per_sample_seeded",
    placement="declared",
    produces=("marker",),
)
class SyntheticMarkerTransform(NativeStage, Transform):
    _plane_stage = "SyntheticMarkerTransform"

    def __init__(
        self,
        num_markers: int = 8,
        sigma_px: float = 2.0,
        amplitude: float = 0.5,
        seed: int | None = None,
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if num_markers < 1:
            raise ValueError(f"num_markers must be >= 1; got {num_markers}")
        if sigma_px <= 0 or amplitude <= 0:
            raise ValueError(f"sigma_px and amplitude must be > 0; got {sigma_px}, {amplitude}")
        self.num_markers = int(num_markers)
        self.sigma_px = float(sigma_px)
        self.amplitude = float(amplitude)
        self.seed = seed
        self.run_seed = run_seed

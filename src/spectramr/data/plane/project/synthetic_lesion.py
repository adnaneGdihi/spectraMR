"""``SyntheticLesionTransform`` as a Rust stage (``transforms::project::lesion``). The constructor checks are the owner's; the lesion draws
come from a Philox stream keyed as the owner's generator, equal to its draws in distribution only."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.synthetic_lesion_params import _LESION_PRESETS


@register_transform(
    "synthetic_lesion",
    randomness="train_only",
    placement="declared",
    modifies=("input", "target"),
)
class SyntheticLesionTransform(NativeStage, Transform):
    _plane_stage = "SyntheticLesionTransform"

    def __init__(
        self,
        lesion_type: str | dict[str, float] = "wmh",
        n_lesions: int = 1,
        radius_voxels: tuple[float, float] = (3.0, 8.0),
        intensity_jitter: float = 0.1,
        keys: Sequence[str] = ("input", "target"),
        require_tissue_params: bool = False,
        seed: int | None = None,
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(lesion_type, str):
            if lesion_type not in _LESION_PRESETS:
                raise ValueError(
                    f"lesion_type must be one of {list(_LESION_PRESETS)} "
                    f"or a custom dict, got {lesion_type!r}."
                )
            shifts = dict(_LESION_PRESETS[lesion_type])
        else:
            for k in ("d_rho", "d_t1", "d_t2"):
                if k not in lesion_type:
                    raise ValueError(
                        f"custom lesion_type must contain {k!r}; got {sorted(lesion_type)}."
                    )
            shifts = dict(lesion_type)
        if n_lesions < 1:
            raise ValueError(f"n_lesions must be >= 1, got {n_lesions}")
        if radius_voxels[0] <= 0 or radius_voxels[1] <= 0:
            raise ValueError(f"radius_voxels must be positive; got {radius_voxels}")
        if intensity_jitter < 0:
            raise ValueError(f"intensity_jitter must be >= 0, got {intensity_jitter}")
        self.d_rho = float(shifts["d_rho"])
        self.d_t1 = float(shifts["d_t1"])
        self.d_t2 = float(shifts["d_t2"])
        self.n_lesions = int(n_lesions)
        self.radius_voxels = (float(radius_voxels[0]), float(radius_voxels[1]))
        self.intensity_jitter = float(intensity_jitter)
        self.keys = tuple(keys)
        self.require_tissue_params = bool(require_tissue_params)
        self.seed = seed
        self.run_seed = run_seed

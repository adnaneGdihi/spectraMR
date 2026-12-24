"""``CoilDropout`` and ``CoilSubset`` as one Rust stage (``transforms::project::coils``).

The constructors' checks run in Rust (``plane_project_check``) with the owner's messages.
``CoilDropout`` draws its keep set from the plane's stream ``"CoilDropout"`` (the owner draws
from torch's global RNG: equal in distribution only); ``replay={"CoilDropout": {"keep": ...}}``
replays a recorded keep set. Both are plain transforms, as the owners,
so each records its own history entry.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import NON_COIL_KEYS
from spectramr.data.stage_common import stage_records


@register_transform(
    "coil_dropout",
    randomness="train_only",
    placement="coil_select",
    produces=("coil_keep",),
    modifies=(
        "input",
        "target",
        "kspace",
        "sensitivity_complex",
        "sensitivity",
        "noise_covariance",
    ),
)
class CoilDropout(NativeStage, Transform):
    _plane_stage = "CoilDropout"
    _non_coil_keys = NON_COIL_KEYS
    applied_record = stage_records.coil_dropout_record

    def __init__(self, *, probability: float, min_coils: int = 2) -> None:
        super().__init__()
        native.plane_project_check(
            "CoilDropout", {"probability": probability, "min_coils": min_coils}
        )
        self.drop_probability = float(probability)
        self.min_coils = int(min_coils)

    def _plane_options(self) -> dict[str, object]:
        return {
            "probability": self.drop_probability,
            "min_coils": self.min_coils,
            "non_coil_keys": list(self._non_coil_keys),
        }


@register_transform(
    "coil_subset",
    randomness="none",
    placement="coil_select",
    produces=("coil_keep", "target_full_coil"),
    modifies=(
        "input",
        "target",
        "kspace",
        "sensitivity_complex",
        "sensitivity",
        "noise_covariance",
    ),
)
class CoilSubset(NativeStage, Transform):
    _plane_stage = "CoilSubset"
    _non_coil_keys = NON_COIL_KEYS
    applied_record = stage_records.coil_subset_record

    def __init__(self, *, keep: Sequence[int], reference: str = "full") -> None:
        super().__init__()
        native.plane_project_check("CoilSubset", {"keep": keep, "reference": reference})
        self.kept_coils = tuple(int(i) for i in keep)
        self.reference = reference

    def _plane_options(self) -> dict[str, object]:
        return {
            "keep": self.kept_coils,
            "reference": self.reference,
            "non_coil_keys": list(self._non_coil_keys),
        }

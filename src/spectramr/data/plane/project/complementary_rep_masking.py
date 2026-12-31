"""``ComplementaryRepMasking`` as a Rust stage (``transforms::project::rep_masking``).

``pattern`` resolves through the owner's ``resolve_pattern`` (the sampling-pattern registry), so
its refusals are the owner's; the other checks run in Rust with the owner's messages. Masks are
drawn from Philox streams keyed by ``seed``, ``file_id``, the slice and ``m1``/``m2`` (never the
pass), equal to the owner's CRC32/torch draws in distribution only.
"""

from __future__ import annotations

from collections.abc import Mapping

from spectramr.core.native_extension import installed_solvers
from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.rep_mask_patterns import CARTESIAN_1D, PARTIAL_FOURIER, resolve_pattern

_STAGE = "ComplementaryRepMasking"


def _refuse_an_unread_block(pattern: Mapping[str, object]) -> None:
    """Raise when the installed library does not read a pattern block. An older one takes any
    block in its check and fails on it in the loader, so it is asked to refuse a fraction of 0."""
    nothing = {"name": PARTIAL_FOURIER, "fraction": 0.0, "side": "positive"}
    options = {"acceleration": 1.0, "center_fraction": 0.0, "mode": "same", "pattern": nothing}
    try:
        native.plane_project_check(_STAGE, options)
    except ValueError:
        return
    raise ValueError(
        f"complementary_rep_masking: the installed {installed_solvers()} does not draw the pattern "
        f"{pattern.get('name')!r}, which needs a newer build."
    )


@register_transform(
    "complementary_rep_masking",
    randomness="per_sample_seeded",
    placement="declared",
    produces=("mask", "loss_mask", "measured_kspace"),
    requires=("input", "file_id"),
)
class ComplementaryRepMasking(NativeStage, Transform):
    _plane_stage = _STAGE

    def __init__(
        self,
        acceleration: float = 2.0,
        center_fraction: float = 0.08,
        mode: str = "independent",
        seed: int = 0,
        pattern: str | Mapping[str, object] = CARTESIAN_1D,
    ) -> None:
        super().__init__()
        #: A name, or the block ``{name: partial_fourier, fraction, side}``.
        self.pattern = dict(pattern) if isinstance(pattern, Mapping) else resolve_pattern(pattern)
        if isinstance(pattern, Mapping):
            _refuse_an_unread_block(pattern)
        native.plane_project_check(
            _STAGE,
            {
                "acceleration": acceleration,
                "center_fraction": center_fraction,
                "mode": mode,
                "pattern": self.pattern,
            },
        )
        self.acceleration = float(acceleration)
        self.center_fraction = float(center_fraction)
        self.mode = mode
        self.seed = int(seed)

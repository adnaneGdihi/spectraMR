"""``PhaseShiftTransform``, ``TemporalFlipTransform`` and ``FrameDropoutTransform`` as Rust stages
(``transforms::project::temporal``).

The owners draw from torch's global generator; here each draw comes from the stage's stream in
the active ``draw_scope``, equal in distribution only. ``plane_stage_apply(..., replay=...)``
replays the owner's draws (``shift``, ``u``, ``keep``) for the bitwise parity.
"""

from __future__ import annotations

from spectramr.data.plane.transform import NativeStage, Transform


class PhaseShiftTransform(NativeStage, Transform):
    _plane_stage = "PhaseShiftTransform"

    def __init__(
        self,
        max_shift: int = 4,
        image_keys: tuple[str, ...] = ("input", "target"),
        include_zero: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if max_shift < 0:
            raise ValueError("max_shift must be >= 0")
        self.max_shift = max_shift
        self.image_keys = image_keys
        self.include_zero = include_zero


class TemporalFlipTransform(NativeStage, Transform):
    _plane_stage = "TemporalFlipTransform"

    def __init__(self, p: float = 0.5, image_keys: tuple[str, ...] = ("input", "target"), **kwargs):
        super().__init__(**kwargs)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = p
        self.image_keys = image_keys


class FrameDropoutTransform(NativeStage, Transform):
    _plane_stage = "FrameDropoutTransform"

    def __init__(
        self,
        dropout_rate: float = 0.1,
        image_keys: tuple[str, ...] = ("input", "target"),
        only_input: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not 0.0 <= dropout_rate <= 1.0:
            raise ValueError("dropout_rate must be in [0, 1]")
        self.dropout_rate = dropout_rate
        self.image_keys = image_keys
        self.only_input = only_input

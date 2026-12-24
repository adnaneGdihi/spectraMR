"""``CoilCombineTransform`` (``transforms::project::combine``) and ``ComplexToRealTransform``
(``transforms::project::layout``) as Rust stages.

The constructor's checks run in Rust (``plane_project_check``) with the owner's messages. The
owner reads a real image with an even channel count above two as interleaved coil pairs
(F2/E10); this class names that choice for the stage (``_real_input``) instead of leaving it
implicit. ``rss`` hands the real RSS to ``fft2c``, which reads an even slice count as re/im pairs of
adjacent slices; ``_rss_volume_pairing`` names that rule (``"slice_interleave"``, the owner's)
against ``"zero_imag"``. An unknown ``method`` raises when the chain is built, with the owner's
message.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import COIL_COMBINE_KSPACE_KEYS
from spectramr.data.plane_spec.rules import rule
from spectramr.data.stage_common.stage_keys import COMPLEX_TO_REAL_KEYS


class ComplexToRealTransform(NativeStage, Transform):
    """The owner narrows an interleaved complex128 image to float32 (``.float()``); that choice is
    the ``coil.interleaved_dtype`` rule (``float32``, or ``source`` to keep float64)."""

    _plane_stage = "ComplexToRealTransform"
    _interleaved_dtype = rule("coil.interleaved_dtype").value
    KSPACE_KEYS = COMPLEX_TO_REAL_KEYS

    def __init__(self, keys: list[str] | None = None, interleave: bool = True):
        super().__init__()
        self.keys = keys or list(self.KSPACE_KEYS)
        self.interleave = interleave

    def _plane_options(self) -> dict[str, object]:
        return {
            "keys": list(self.keys),
            "interleave": self.interleave,
            "interleaved_dtype": self._interleaved_dtype,
        }


class CoilCombineTransform(NativeStage, Transform):
    _plane_stage = "CoilCombineTransform"
    _real_input = rule("coil.real_input").value
    _rss_volume_pairing = rule("dataset.rss_volume_pairing").value
    KSPACE_KEYS: ClassVar[set[str]] = set(COIL_COMBINE_KSPACE_KEYS)

    def __init__(
        self,
        method: Literal["rss", "rss_image", "rss_per_channel", "sense"] = "rss",
        keys: list[str] | None = None,
        sensitivity_key: str = "sensitivity_complex",
        channel_groups: int = 1,
    ):
        super().__init__()
        native.plane_project_check(
            "CoilCombineTransform",
            {
                "method": method,
                "keys": keys,
                "sensitivity_key": sensitivity_key,
                "channel_groups": channel_groups,
            },
        )
        self.channel_groups = channel_groups
        self.method = method
        self.keys = keys or list(self.KSPACE_KEYS)
        self.sensitivity_key = sensitivity_key

    def _plane_options(self) -> dict[str, object]:
        return {
            "method": self.method,
            "keys": list(self.keys),
            "sensitivity_key": self.sensitivity_key,
            "channel_groups": self.channel_groups,
            "real_input": self._real_input,
            "pairing": self._rss_volume_pairing,
            "mount": "chain",
            "precision": "single",
        }

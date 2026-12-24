"""Backbone-branch-owned knobs of the k-space generator."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.models.generators.kwarg_namespace import (
    keys_named_in,
)

logger = logging.getLogger(__name__)


def never_read(backbone: str, pure: bool, kw: Mapping[str, Any]) -> bool:
    """The reader predicate of a knob no construction branch reads."""
    return False


#: Knobs one construction branch reads: ``(owner, values a non-reader may carry)``. The
#: carried values are inert corpus defaults, refused once the arms drop the key.
_BRANCH_OWNED_KNOBS: dict[
    str, tuple[Callable[[str, bool, Mapping[str, Any]], bool], str, frozenset[Any]]
] = {
    "reflect_padding_bottleneck_layers": (
        lambda backbone, pure, kw: backbone == "unet" and pure,
        "backbone_type: unet under force_pure_kspace: true (PureKSpaceUNet)",
        frozenset({0, 2}),
    ),
    "num_res_blocks": (
        lambda backbone, pure, kw: backbone not in {"dit", "kspace_masked"},
        "every backbone_type but dit and kspace_masked, whose builders never read features",
        frozenset({4}),
    ),
    "process_type": (
        never_read,
        "no construction branch (the forward process is kspace_process_type)",
        frozenset({"cold_diffusion"}),
    ),
    "num_physical_coils": (
        lambda backbone, pure, kw: "num_repetitions" in kw,
        "num_repetitions (ComplexRepetitionFusion)",
        frozenset({1, 4}),
    ),
    # The mask family is undersampling.acceleration_type; resolve_undersampling_kwargs
    # reads model_kwargs.acceleration_type only, so this spelling built variable_density.
    "mask_type": (
        never_read,
        "no construction branch (the mask family is undersampling.acceleration_type)",
        frozenset(),
    ),
}


@dataclass(frozen=True)
class KwargRefusal:
    """One reason the constructor refuses an arm, and the ``model_kwargs`` keys it names.

    ``keys`` is empty when the refusal names no key of the arm (e.g. a value merged in
    from another block); the arm is refused all the same.
    """

    keys: tuple[str, ...]
    message: str


def _named_keys(message: str, kw: Mapping[str, Any], selector: bool) -> tuple[str, ...]:
    """The keys of ``kw`` a message names, for the sub-rules that judge several keys at once.

    Every such message names ``backbone_type`` as context; it is a refused key only where the
    rule refuses the backbone choice itself (``selector``).
    """
    return tuple(k for k in keys_named_in(kw, message) if selector or k != "backbone_type")


def _branch_owned_knob_refusals(
    backbone_type: str, force_pure_kspace: bool, kw: Mapping[str, Any]
) -> list[KwargRefusal]:
    """A non-default branch-owned knob on a backbone whose construction path never reads it."""
    defects = []
    for key, (reads, owner, inert) in _BRANCH_OWNED_KNOBS.items():
        if key not in kw or reads(backbone_type, force_pure_kspace, kw):
            continue
        value = kw[key]
        if not any(value == v for v in inert):
            defects.append(
                KwargRefusal(
                    (key,),
                    f"model_kwargs.{key}={value!r} is read only by {owner} (got "
                    f"backbone_type={backbone_type!r}, force_pure_kspace={force_pure_kspace}). "
                    "Remove the key.",
                )
            )
    return defects

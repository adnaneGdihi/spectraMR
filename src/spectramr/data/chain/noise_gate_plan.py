"""Which subject images the ULF noise gate clips, decided once from the contrast blocks.

``data.input_contrast.noise_gate`` and ``data.target_contrast.noise_gate`` name a contrast,
not a subject key. The paired datasets serve the input contrast as ``input`` and the target
contrast as ``target``, except under ``pairing.bidirectional_mode: hf_to_ulf``, where they
swap the arms. :func:`resolve_noise_gate` maps the declaration to keys; the chain row
:func:`append_noise_gate` mounts :class:`NoiseGateTransform` on them just before image
normalization, and :meth:`NoiseGatePlan.provenance` stamps the decision in the run record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.stage_constants import NOISE_GATE_MASK_VALUE, NOISE_GATE_PERCENTILE
from spectramr.data.signal_domain import is_kspace_dataset_type

__all__ = ["NoiseGatePlan", "append_noise_gate", "resolve_noise_gate"]

_INPUT_BLOCK = "data.input_contrast"
_TARGET_BLOCK = "data.target_contrast"

#: The contrast block feeding each subject key, per translation direction.
_SOURCE_OF_KEY: dict[str, dict[str, str]] = {
    "ulf_to_hf": {"input": _INPUT_BLOCK, "target": _TARGET_BLOCK},
    "hf_to_ulf": {"input": _TARGET_BLOCK, "target": _INPUT_BLOCK},
}


@dataclass(frozen=True)
class NoiseGatePlan:
    """The gated subject keys and the contrast block that declared each.

    Attributes:
        keys: Subject image keys the gate clips, in ``input``, ``target`` order.
        sources: The declaring block of each key, aligned with ``keys``.
        bidirectional_mode: ``data.pairing.bidirectional_mode`` the mapping used.
    """

    keys: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    bidirectional_mode: str | None = None

    def provenance(self) -> dict[str, Any]:
        """Declared versus applied, for the run record; stamped when off too."""
        return {
            "applied": bool(self.keys),
            "keys": dict(zip(self.keys, self.sources, strict=True)),
            "bidirectional_mode": self.bidirectional_mode,
            "threshold_percentile": NOISE_GATE_PERCENTILE,
            "mask_value": NOISE_GATE_MASK_VALUE,
            "placement": StagePlacement.IMAGE_NORMALIZE.value,
            "order": "after the mask, before image normalization",
            "statistics": "per key, per subject, kthvalue of |x| at the percentile",
        }


def _declares_gate(block: Any) -> bool:
    return block is not None and bool(block.noise_gate)


def resolve_noise_gate(data: Any) -> NoiseGatePlan:
    """The gate's keys from ``data.input_contrast``/``data.target_contrast``.

    Raises:
        ValueError: A contrast declares the gate under a direction whose key mapping is
            not one-to-one: an autoencode mode, or unpaired training with ``hf_to_ulf``
            (the train pools never swap, the validation set does).
    """
    declared = {
        _INPUT_BLOCK: _declares_gate(getattr(data, "input_contrast", None)),
        _TARGET_BLOCK: _declares_gate(getattr(data, "target_contrast", None)),
    }
    if not any(declared.values()):
        return NoiseGatePlan()
    mode = data.pairing.bidirectional_mode
    if mode not in _SOURCE_OF_KEY:
        raise ValueError(
            f"noise_gate is declared on {[b for b, on in declared.items() if on]} but "
            f"data.pairing.bidirectional_mode={mode!r} feeds one contrast to both keys; "
            f"the gate is defined for {sorted(_SOURCE_OF_KEY)}."
        )
    if mode == "hf_to_ulf" and data.pairing.unpaired_training:
        raise ValueError(
            "noise_gate with data.pairing.unpaired_training and bidirectional_mode='hf_to_ulf' "
            "gates different contrasts in the train and validation chains (the unpaired train "
            "pools are not swapped); declare ulf_to_hf or drop the gate."
        )
    pairs = [(key, block) for key, block in _SOURCE_OF_KEY[mode].items() if declared[block]]
    return NoiseGatePlan(
        keys=tuple(key for key, _ in pairs),
        sources=tuple(block for _, block in pairs),
        bidirectional_mode=mode,
    )


def append_noise_gate(transforms: list, config: Any) -> None:
    """Mount the gate on the planned keys; refuse where a key holds k-space.

    Raises:
        ValueError: The dataset serves k-space, or ``input`` is gated while the chain has
            put k-space (complex or stacked real/imaginary) in it by the normalization slot.
            A complex image that reaches the gate raises there.
    """
    plan: NoiseGatePlan = config.noise_gate
    if not plan.keys:
        return
    reasons = []
    if is_kspace_dataset_type(config.dataset_type):
        reasons.append(f"data.dataset_type={config.dataset_type!r} serves k-space")
    if "input" in plan.keys:
        reasons.extend(_kspace_input_reasons(config))
    if reasons:
        raise ValueError(
            f"noise_gate on {list(plan.keys)} clips real magnitudes only, but "
            + "; ".join(reasons)
            + "."
        )
    transforms.append(PLANE.twin("NoiseGateTransform")(plan.keys))


def _kspace_input_reasons(config: Any) -> list[str]:
    """Why ``input`` holds k-space or stacked real/imaginary parts when the gate runs."""
    reasons = []
    if config.output_domain != "image":
        reasons.append(f"data.domain.output={config.output_domain!r} serves k-space as input")
    if config.preserve_complex:
        reasons.append("the model takes complex input (use_complex_conv / force_pure_kspace)")
    if config.keep_measurement == "acquired":
        reasons.append("data.coils.keep_measurement='acquired' serves the measured k-space")
    if config.digital_twin_apply and config.digital_twin_config is not None:
        reasons.append("the digital-twin transform writes real/imaginary k-space into input")
    if config.trajectory_type == "cartesian" and loader_masks_lines(config.acceleration):
        reasons.append("the Cartesian loader mask writes real/imaginary k-space into input")
    return reasons

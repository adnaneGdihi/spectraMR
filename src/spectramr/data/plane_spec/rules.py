"""The one table of owner-versus-correct choices the plane carries.

Each row is a place where the Python owner does one thing and a plain port could do another.
The table picks the owner's value; Rust lists the values it serves in ``plan/rules.rs`` from the
name table its parse site reads, and ``plane_spec_check`` refuses any other. No config knob reads
the table. The plan stamps the values in clear as ``plane_rules``.
"""

from __future__ import annotations

from dataclasses import dataclass

from spectramr.data.plane_spec.errors import PlaneRefused


@dataclass(frozen=True)
class RuleChoice:
    """One rule: its owner value and the Python ``readers`` (``module:Qualname``) that hand it to
    Rust by calling :func:`rule`. A row with no reader records a Rust constant."""

    id: str
    value: str | int
    readers: tuple[str, ...]


_COIL = "spectramr.data.plane.project.kspace_coil_transforms"
_NORM = "spectramr.data.plane.project.normalization"
_IMAGE_STAGE = "spectramr.data.chain.image_stage"
_UNIVERSAL = "spectramr.data.plane.datasets.universal"

_ROWS = (
    # The owner's ``.float()``; Rust ``layout.rs`` INTERLEAVED_DTYPE.
    RuleChoice("coil.interleaved_dtype", "float32", (f"{_COIL}:ComplexToRealTransform",)),
    # Rust ``combine.rs`` RealInput.
    RuleChoice("coil.real_input", "even_channels_are_pairs", (f"{_COIL}:CoilCombineTransform",)),
    # Rust ``coils/kspace.rs`` Pairing.
    RuleChoice(
        "dataset.rss_volume_pairing",
        "slice_interleave",
        (f"{_COIL}:CoilCombineTransform", f"{_UNIVERSAL}:UniversalMRIDataset"),
    ),
    # Rust ``normalize.rs`` Magnitude; k-space normalization fixes owner_layouts in Rust.
    RuleChoice("kspace.magnitude", "owner_layouts", (f"{_NORM}:ImageNormalizationTransform",)),
    # Rust ``normalize.rs`` ZeroStd.
    RuleChoice(
        "kspace.zero_std",
        "add_eps",
        (f"{_NORM}:ImageNormalizationTransform", f"{_IMAGE_STAGE}:_z_normalization"),
    ),
    # The owner's ``_kspace_patch_scale``; Rust ``kspace_scale.rs`` PatchDims.
    RuleChoice("patch.dims", "owner_magnitude_shape", (f"{_NORM}:KSpaceNormalizationTransform",)),
    # Rust ``undersample.rs`` MASK_SEED, not the line_mask stream (1234).
    RuleChoice("undersample.mask_seed", 42, ()),
    # The Python writer stores numpy's 0; Rust ``cast_output.rs`` CastNan serves only raise.
    RuleChoice("writer.cast_nan", "raise", ("spectramr.data.plane.writers.service",)),
)

PLANE_RULES: dict[str, RuleChoice] = {row.id: row for row in _ROWS}
if len(PLANE_RULES) != len(_ROWS):
    raise ValueError("plane rules: a rule id is declared twice")


def rule(rule_id: str) -> RuleChoice:
    """The row of ``rule_id``; an unknown id raises and lists the known ones."""
    try:
        return PLANE_RULES[rule_id]
    except KeyError:
        raise PlaneRefused(
            "rule", rule_id, None, f"unknown rule id; known: {sorted(PLANE_RULES)}"
        ) from None


def rule_values() -> dict[str, str | int]:
    """Every rule's owner value, as stamped in the plan."""
    return {rule_id: PLANE_RULES[rule_id].value for rule_id in sorted(PLANE_RULES)}


__all__ = ["PLANE_RULES", "RuleChoice", "rule", "rule_values"]

"""The static mask vocabulary and its map to accelerator names."""

from enum import Enum


class MaskType(Enum):
    """Types of sampling masks."""

    UNIFORM_CARTESIAN = "uniform_cartesian"
    CARTESIAN_LINES = "cartesian_lines"  # [PHYSICS] Cartesian Line-Based Sampling
    VARIABLE_DENSITY = "variable_density"
    RADIAL = "radial"
    SPIRAL = "spiral"
    # [Experiment 11] Cartesian Mask Expansion
    EQUISPACED = "equispaced"
    GAUSSIAN = "gaussian"
    RANDOM = "random"
    # [Experiment 11 — FDB baseline] Peripheral-to-central Cartesian.
    # Keeps the high-frequency periphery and skips the low-frequency
    # center initially. Used by the Frequency-Decomposed Bridge schedule
    # (FDB) which acquires peripheral first then bridges inward.
    # See TODO/backlog_baseline_replication_experiment_11.md Phase A.3.
    CARTESIAN_PERIPHERAL = "cartesian_peripheral"
    # [Breakthrough 2026] Schramm-Loewner Evolution conformal trajectory.
    # Driven by Brownian motion with rate sqrt(kappa); Hausdorff dimension
    # min(1 + kappa/8, 2). See infrastructure/physics/sampling/mask_generator/sle_trajectory.py.
    SLE_KAPPA = "sle_kappa"


#: ``MaskType`` members with no accelerator equivalent: they exist only on the
#: static, timestep-free mask path (metrics, dataset transforms). Every OTHER
#: member must be a name ``SamplingPatternRegistry`` also accepts, so a pattern
#: name means one thing regardless of which path a caller reaches.
#:
#: Module-level on purpose: a plain assignment inside an ``Enum`` body becomes a
#: member, not a class attribute, which would add a frozenset to ``MaskType``.
#: Enforced by tests/unit/infrastructure/physics/test_masktype_registry_agreement.py.
STATIC_ONLY_MASK_TYPES: frozenset[str] = frozenset(
    {"cartesian_lines", "cartesian_peripheral", "sle_kappa"}
)

#: Canonical accelerator names that have a static, timestep-free equivalent, and
#: which ``MaskType`` renders them as. Lives beside ``MaskType`` because that is
#: the vocabulary being mapped INTO; ``kspace_masks`` used to carry its own copy,
#: which is how the two drifted.
#:
#: A canonical name absent from this map is accelerator-only: the static path
#: must raise for it rather than degrade to uniform sampling (pitfall #9).
ACCELERATOR_TO_MASK_TYPE: dict[str, MaskType] = {
    "uniform_cartesian": MaskType.UNIFORM_CARTESIAN,
    "equispaced": MaskType.EQUISPACED,
    "variable_density": MaskType.VARIABLE_DENSITY,
    "variable_density_2d_gaussian": MaskType.GAUSSIAN,
    "random_cartesian": MaskType.RANDOM,
    "radial": MaskType.RADIAL,
    "spiral": MaskType.SPIRAL,
    # `linear` has no static pattern of its own and has always rendered as
    # uniform_cartesian here. KSpaceMaskGenerator's default_pattern IS "linear",
    # so dropping this entry breaks the default rather than some exotic arm.
    "linear": MaskType.UNIFORM_CARTESIAN,
}

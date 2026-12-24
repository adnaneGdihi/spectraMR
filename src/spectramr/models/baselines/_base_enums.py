"""Declaration enums of the baseline-adapter contract."""

from enum import StrEnum


class FFTNorm(StrEnum):
    """FFT normalisation conventions.

    This repo's canonical convention is ``"ortho"`` (orthonormal,
    centered). Adapters whose upstream uses a different convention
    must declare it here so a shim can be wrapped at the adapter
    boundary; never reimplement the normalisation inside the model.
    """

    ORTHO = "ortho"
    BACKWARD = "backward"  # numpy / scipy default
    FORWARD = "forward"


class UpstreamLossFamily(StrEnum):
    """The objective an upstream's own training step computes.

    Declared so a strategy can refuse an arm whose ``losses:`` block names a
    different family from the one the paper's code will actually minimise
    (non-negotiable 8). CDiffMR and Shen both use L1; FDB uses MSE on x_0.
    """

    L1 = "l1"
    L2 = "l2"


class CoilHandling(StrEnum):
    """Coil-combination strategies expected by the adapter."""

    RSS = "rss"
    MULTI_COIL_KSPACE = "multi_coil_kspace"
    SENSE_COMBINED = "sense_combined"


class ValidationMaskSource(StrEnum):
    """Who owns the validation mask an adapter reconstructs.

    ``cohort_ladder``: the strategy builds the k-space cohort's rung mask and passes it in.
    ``own_ladder``: the adapter's method samples only from its own mask table, so the
    strategy asks :meth:`BaselineAdapter.validation_mask` for the mask at each level.
    """

    COHORT_LADDER = "cohort_ladder"
    OWN_LADDER = "own_ladder"

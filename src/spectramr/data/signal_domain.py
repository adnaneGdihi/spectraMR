"""Which ``dataset_type`` values deliver k-space rather than images.

One home for a fact that decides real behaviour and was previously a
function-local constant inside ``infrastructure/validation/spec_card.py`` —
unreachable from the data layer, which must not import ``infrastructure/``
(non-negotiable #5).

The distinction is load-bearing rather than cosmetic. ``subject["input"]`` means
opposite things across it: on an image arm it is an image, on a k-space arm it
IS the k-space. Any transform that resolves its source by key name has to know
which, or it will silently treat measured k-space as an image — which is exactly
how ``PhysicsSynchronization`` came to apply a second forward FFT to it
(audit A4).
"""

from __future__ import annotations

from spectramr.config.schemas.enums import OutputDomain

#: ``dataset_type`` values that serve raw (multi-coil) k-space.
#:
#: Membership is the union of this set and a ``"kspace" in <type>`` substring
#: test, because the corpus spells the family several ways
#: (``bart_kspace``, ``fastmri_kspace``, …) and enumerating every one has
#: already proven to drift.
KSPACE_DATASET_TYPES: frozenset[str] = frozenset(
    {
        "kspace",
        "m4raw",
        "fastmri",
        "fastmri_kspace",
        "fastmri_brain",
        "fastmri_knee",
        "fastmri_cardiac",
        "fastmri_multicoil",
        # Phase-contrast slices: input/target are multicoil k-space per encoding.
        "flow_synthetic",
        # Multicoil samples off the grid; the target is an image.
        "noncartesian_samples",
    }
)

__all__ = [
    "IMAGE_DOMAIN_COIL_MODES",
    "KSPACE_DATASET_TYPES",
    "is_complex_kspace_input",
    "is_kspace_dataset_type",
]


def is_kspace_dataset_type(dataset_type: str | None) -> bool:
    """Whether ``dataset_type`` serves k-space as its primary signal.

    Args:
        dataset_type: The ``data.dataset_type`` value; ``None`` is treated as
            image-domain, matching the schema default.

    Returns:
        ``True`` when the arm's ``input``/``target`` carry k-space.
    """
    if not dataset_type:
        return False
    name = str(dataset_type)
    return "kspace" in name or name in KSPACE_DATASET_TYPES


#: Coil modes whose output is one real magnitude image, not complex coil data; the dataset
#: serves an image in them whatever its ``dataset_type`` says.
IMAGE_DOMAIN_COIL_MODES: frozenset[str] = frozenset({"rss_image", "magnitude"})


def is_complex_kspace_input(
    dataset_type: str | None,
    coil_processing_mode: str | None,
    *,
    coil_combine_pending: bool = False,
    declared_output: str | None = None,
) -> bool:
    """Whether the served input is complex k-space at the chain position asked about.

    ``rss_image`` collapses the coils to a real magnitude before the augmentation
    and sync block, unless the combine is still pending there (it runs after the
    loader's masking, so the input is still multi-coil complex k-space). The
    augmentation block, the ``PhysicsSynchronization`` gate and predict's
    interleaving all ask this one question; predict runs after every combine, so
    it passes ``coil_combine_pending=False``.

    Args:
        dataset_type: The ``data.dataset_type`` value.
        coil_processing_mode: The arm's ``coils.processing_mode``.
        coil_combine_pending: Whether the ``rss_image`` combine has not yet run at
            this position.
        declared_output: The arm's ``data.domain.output``; a k-space value makes a
            route that is not k-space by type (``preprocessed``) serve k-space.

    Returns:
        ``True`` when the input there is complex k-space, so intensity, artifact and
        spatial transforms see complex data and a forward FFT must not be applied.
    """
    declares_kspace = declared_output is not None and OutputDomain(declared_output).serves_kspace
    if not (declares_kspace or is_kspace_dataset_type(dataset_type)):
        return False
    return coil_combine_pending or coil_processing_mode not in IMAGE_DOMAIN_COIL_MODES

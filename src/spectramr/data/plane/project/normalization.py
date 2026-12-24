"""``ImageNormalizationTransform`` as a Rust stage (``transforms::project::normalize``).

Two owner behaviours are named for the stage instead of left implicit: a zero-std z-score
divides by ``eps`` (``_zero_std = "add_eps"``), and a real image's magnitude follows
``compute_magnitude``'s layout rules, which read an even channel count as Re/Im pairs
(``_magnitude = "owner_layouts"``).
"""

from __future__ import annotations

from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.normalization.kspace_scale import _SOURCE_KSPACE_KEYS
from spectramr.data.normalization.kspace_spec import enabled_kspace_spec
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.rules import rule
from spectramr.data.stage_common.stage_keys import (
    IMAGE_NORMALIZATION_KEYS,
    KSPACE_NORMALIZATION_IMAGE_KEYS,
    KSPACE_NORMALIZATION_KEYS,
)


class ImageNormalizationTransform(NativeStage, Transform):
    _plane_stage = "ImageNormalizationTransform"
    _zero_std = rule("kspace.zero_std").value
    _magnitude = rule("kspace.magnitude").value
    IMAGE_KEYS = IMAGE_NORMALIZATION_KEYS

    def __init__(self, spec: ImageNormalizationSpec) -> None:
        super().__init__()
        self.spec = spec

    def _plane_options(self) -> dict[str, object]:
        c = self.spec.config
        return {
            "strategy": c.strategy.value,
            "eps": c.eps,
            "out_range": tuple(c.out_range),
            "percentile": c.percentile,
            "clamp": c.clamp,
            "min_scale": c.min_scale,
            "source": self.spec.source,
            "zero_std": self._zero_std,
            "magnitude": self._magnitude,
        }


class KSpaceNormalizationTransform(NativeStage, Transform):
    """The owner's k-space normalization (``transforms::project::kspace_norm``). ``spec`` is the
    owner's ``KSpaceNormalizationSpec``, whose constructor checks the options.

    ``_patch_dims = "owner_magnitude_shape"`` names the owner's centre patch: it is cut on axes
    1 and 2 of ``compute_magnitude``'s output, which for real interleaved input are the size-1
    pair axis and ``H`` (``_kspace_patch_scale``), not ``H`` and ``W``.
    """

    _plane_stage = "KSpaceNormalizationTransform"
    _patch_dims = rule("patch.dims").value
    KSPACE_KEYS = KSPACE_NORMALIZATION_KEYS
    IMAGE_KEYS = KSPACE_NORMALIZATION_IMAGE_KEYS
    SOURCE_KSPACE_KEYS = _SOURCE_KSPACE_KEYS

    def __init__(
        self,
        percentile: float = 0.99,
        eps: float = 1e-8,
        log_scaling: bool = False,
        center_fraction: float | None = None,
        scale_domain: str = "kspace",
        phase_encode_axis: int | None = None,
        scale_reference: str = "target",
    ) -> None:
        super().__init__()
        options = {
            "percentile": percentile,
            "eps": eps,
            "log_scaling": log_scaling,
            "center_fraction": center_fraction,
            "scale_domain": scale_domain,
            "phase_encode_axis": phase_encode_axis,
            "scale_reference": scale_reference,
        }
        self.spec = enabled_kspace_spec(**options)

    def _plane_options(self) -> dict[str, object]:
        s = self.spec
        return {
            "percentile": s.percentile,
            "eps": s.eps,
            "log_scaling": s.log_scaling,
            "center_fraction": s.center_fraction,
            "scale_domain": s.scale_domain,
            "phase_encode_axis": s.phase_encode_axis,
            "scale_reference": s.scale_reference,
            "patch_dims": self._patch_dims,
        }

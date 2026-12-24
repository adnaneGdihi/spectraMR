"""Resample and crop-or-pad blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ResampleStrategy = Literal["reference", "isotropic"]


Interpolation = Literal["nearest", "linear", "bspline"]


PaddingMode = Literal["zero", "reflect", "edge"]


CropStrategy = Literal["center", "foreground", "corner"]


class ResampleConfigSchema(BaseModel):
    """Spatial resampling configuration for variable-shape MRI data.

    Three strategies, all opt-in via ``enabled=true``:

    - ``reference``: use the legacy hardcoded ``_ResampleToReferenceTransform``
      which infers a target affine from the first subject. Preserves
      pre-Phase-4 behavior.
    - ``isotropic``: resample every subject to a fixed voxel spacing
      (in mm). Useful when input data has heterogeneous resolution
      (e.g. ULF 1.5×1.5×4 mm and HF 1×1×1 mm).

    For fixed-shape canonical-bounding-box normalization (independent
    of spacing), see :class:`CropOrPadConfigSchema` — the two compose
    cleanly: resample to a canonical spacing, then crop/pad to a
    canonical shape.

    ``anti_aliasing=true`` applies a Gaussian pre-filter on downsample
    paths — critical for k-space training because aliasing in image
    space leaks into k-space high frequencies.
    """  # noqa: RUF002

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master switch. When False (default), the hardcoded "
        "_ResampleToReferenceTransform path is used (preserves "
        "pre-Phase-4 behavior).",
    )
    strategy: ResampleStrategy = Field(
        default="reference",
        description="Resampling strategy — see class docstring.",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description="Voxel spacing in mm for strategy='isotropic'. "
        "Required when strategy='isotropic'.",
    )
    interpolation: Interpolation = Field(
        default="bspline",
        description="Interpolation kernel. ``bspline`` is the TorchIO "
        "default for intensity images; use ``nearest`` for label maps.",
    )
    anti_aliasing: bool = Field(
        default=True,
        description="Gaussian pre-filter on downsample. CRITICAL for "
        "k-space-aware training — aliasing in image space leaks into "
        "k-space high frequencies. Leave on unless you have a strong reason.",
    )

    @model_validator(mode="after")
    def validate_strategy_requirements(self) -> "ResampleConfigSchema":
        if not self.enabled:
            return self
        if self.strategy == "reference":
            raise ValueError(
                "resample.enabled=true needs resample.strategy='isotropic'. The 'reference' "
                "strategy is the legacy path, selected by enabled=false; enabling this block "
                "with it would be ignored."
            )
        if self.strategy == "isotropic" and self.target_spacing is None:
            raise ValueError(
                "resample.strategy='isotropic' requires "
                "resample.target_spacing to be set (e.g. [1.0, 1.0, 1.0])."
            )
        return self


class CropOrPadConfigSchema(BaseModel):
    """Crop-or-pad to a canonical voxel grid before the model.

    Complements :class:`ResampleConfigSchema` — resample changes voxel
    spacing; crop_or_pad changes voxel COUNT without changing spacing.

    ``padding_mode: reflect`` is the recommended default for MRI:
    zero-padding leaves a hard intensity discontinuity at the volume
    border that bleeds into k-space DC. ``reflect`` keeps the image
    smooth.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master switch. When False, the hardcoded "
        "_EnsureMinimumSpatialSize transform handles min-size padding "
        "(preserves pre-Phase-4 behavior).",
    )
    target_shape: tuple[int, int, int] | None = Field(
        default=None,
        description="Canonical voxel grid shape (H, W, D). Required when enabled.",
    )
    padding_mode: PaddingMode = Field(
        default="reflect",
        description="Padding mode. 'reflect' avoids the zero-padding-induced "
        "k-space DC bleed; 'zero' matches numpy default; 'edge' replicates "
        "the border voxel.",
    )
    crop_strategy: CropStrategy = Field(
        default="center",
        description="When the input is larger than target_shape, how to "
        "select the crop. 'center' is symmetric; 'foreground' centers on "
        "the foreground bounding box (better for skull-stripped brains); "
        "'corner' crops the (0,0,0) corner.",
    )

    @model_validator(mode="after")
    def validate_target_shape_when_enabled(self) -> "CropOrPadConfigSchema":
        if self.enabled and self.target_shape is None:
            raise ValueError(
                "crop_or_pad.enabled=true requires crop_or_pad.target_shape "
                "to be set (e.g. [256, 256, 1])."
            )
        if self.enabled and self.crop_strategy != "center":
            raise ValueError(
                f"crop_or_pad.crop_strategy={self.crop_strategy!r} is not wired: the "
                "TorchIO CropOrPad call always centres. Use 'center'."
            )
        return self

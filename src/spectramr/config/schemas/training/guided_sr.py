"""``training.guided_sr``: the reference sampling and loss weights of ``GuidedSuperResolutionStrategy``.

The weights scale terms the strategy computes inline (the reconstruction aggregate, reference
consistency, content preservation, the adversarial BCE); they are not registered losses, so
none has a ``losses`` list entry to live in. The criteria's constructor arguments live here
too, because an ``l1``/``l2`` list entry configures the reconstruction builder's module and not
the strategy's own reference, content and adversarial terms.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["GuidedSRConfigSchema", "GuidedSRHFEN", "GuidedSRSSIM"]

#: A scalar loss: ``none`` would hand the summed objective a tensor.
ScalarReduction = Literal["mean", "sum"]


def _odd(value: int) -> int:
    if value % 2 == 0:
        raise ValueError(f"must be odd, got {value}")
    return value


class GuidedSRSSIM(BaseModel):
    """Arguments of the strategy's ``SSIMLoss``; defaults are the old literal ``window_size=7``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_size: int = Field(default=7, ge=3, description="Gaussian window side (odd).")
    sigma: float = Field(default=1.5, gt=0.0, description="Gaussian window standard deviation.")
    data_range: float = Field(
        default=1.0, gt=0.0, description="Dynamic range L; the floor of the batch range."
    )
    k1: float = Field(default=0.01, gt=0.0, description="Luminance stabiliser constant K1.")
    k2: float = Field(default=0.03, gt=0.0, description="Contrast stabiliser constant K2.")
    reduction: ScalarReduction = Field(default="mean", description="Reduction of the SSIM map.")
    auto_range: bool = Field(
        default=True, description="Resolve L from each batch instead of data_range."
    )

    _window_odd = field_validator("window_size")(_odd)


class GuidedSRHFEN(BaseModel):
    """Arguments of the strategy's ``HFENLoss``; defaults are its constructor defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kernel_size: int = Field(default=15, ge=3, description="Laplacian-of-Gaussian kernel side.")
    sigma: float = Field(default=1.5, gt=0.0, description="Standard deviation of the Gaussian.")
    normalize: bool = Field(default=True, description="Normalise by the target's edge energy.")
    reduction: ScalarReduction = Field(default="mean", description="Reduction of the error.")

    _kernel_odd = field_validator("kernel_size")(_odd)


class GuidedSRConfigSchema(BaseModel):
    """Reference extraction and inline loss weights of ``GuidedSuperResolutionStrategy``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_mode: Literal["random_slice", "random_slab", "center_slice", "center_slab"] = Field(
        default="random_slice", description="How the partial HF reference is cut from the volume."
    )
    reference_slab_size: int = Field(
        default=1, ge=1, description="Slices of a slab reference (the *_slab modes)."
    )
    lambda_recon: float = Field(
        default=10.0, ge=0.0, description="Scale of the reconstruction loss aggregate."
    )
    lambda_adv: float = Field(
        default=1.0, ge=0.0, description="Weight of the generator's adversarial BCE term."
    )
    lambda_ref_consistency: float = Field(
        default=2.0, ge=0.0, description="Weight of the MSE to the given reference slices."
    )
    lambda_content_preservation: float = Field(
        default=5.0,
        ge=0.0,
        description="Weight of the L1 between the downsampled output and the input.",
    )
    ref_consistency_reduction: ScalarReduction = Field(
        default="mean", description="Reduction of the reference-consistency MSE."
    )
    content_reduction: ScalarReduction = Field(
        default="mean", description="Reduction of the content-preservation L1."
    )
    adv_reduction: ScalarReduction = Field(
        default="mean", description="Reduction of the adversarial BCE (generator and critic)."
    )
    adv_weight: float | None = Field(
        default=None,
        gt=0.0,
        description="BCE rescaling weight applied to both the generator and critic terms.",
    )
    adv_pos_weight: float | None = Field(
        default=None, gt=0.0, description="BCE weight of the positive class (pos_weight)."
    )
    ssim: GuidedSRSSIM = Field(default_factory=GuidedSRSSIM, description="Structural term.")
    hfen: GuidedSRHFEN = Field(default_factory=GuidedSRHFEN, description="Edge term.")

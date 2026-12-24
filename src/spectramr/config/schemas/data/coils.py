"""Coil whitening, dropout and coils blocks."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from spectramr.config.schemas.coil_basis_rules import (
    SUBSET_ON_COMBINED_COILS,
    block_facts,
    coil_basis_refusals,
)
from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class CoilWhiteningConfigSchema(BaseModel):
    """ZCA coil whitening at the head of the transform chain (``coil_whitening``)."""

    model_config = _DATA_SUBBLOCK

    enabled: bool = Field(
        default=False,
        description=(
            "Whiten every coil-carrying key with the Hermitian Sigma^{-1/2} before the k-space "
            "normalisation, so the served noise is unit per coil in raw units and predict "
            "returns raw units. Requires coils.processing_mode: none. "
            "physics.data_consistency.noise_sigma_source: whitened requires it, and it "
            "requires that source."
        ),
    )
    source: Literal["committed", "scan"] = Field(
        default="committed",
        description=(
            "Where Sigma comes from: 'committed' is the measured M4Raw single-repetition "
            "matrix (M4Raw only, 4 coils); 'scan' is each scan's own fit, read from the "
            "data.noise_covariance_root store (required, with noise_covariance_missing: raise)."
        ),
    )


class CoilDropoutConfigSchema(BaseModel):
    """Training-time coil dropout at the head of the train chain (``coil_dropout``)."""

    model_config = _DATA_SUBBLOCK

    probability: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "Per training sample, the probability that a random subset of its coils is kept "
            "and the rest are zeroed in every coil-carrying key (maps renormalised to unit "
            "coil-RSS, noise_covariance rows and columns zeroed) before whitening. 0 mounts "
            "nothing. Requires a coil_agnostic backbone."
        ),
    )
    min_coils: int = Field(
        default=2,
        ge=1,
        description=(
            "Fewest coils a dropped sample keeps; the kept count is uniform in "
            "[min_coils, C - 1]. Must be below the served coil count (raises at apply time)."
        ),
    )


class CoilsConfigSchema(BaseModel):
    """How multi-coil data is reduced before it reaches the model.

    ``coil_processing_mode`` drops its redundant prefix (the block supplies it),
    but ``num_virtual_coils`` keeps its full name: the naming rule is
    ``num_<thing>`` and the thing is virtual coils, so shortening it would
    satisfy the block at the rule's expense.
    """

    model_config = _DATA_SUBBLOCK

    processing_mode: Literal[
        "none", "flatten", "svd", "magnitude", "rss", "rss_per_channel", "rss_image"
    ] = Field(
        default="none",
        description=(
            "How to handle multi-coil data: 'none' keeps original, 'flatten' splits "
            "real/imag per coil, 'svd' compresses to virtual coils, 'rss_per_channel' "
            "returns 2-ch real/imag of the k-space of an image whose real and imaginary "
            "channels were each RSS-reduced over coils (Shen 2024's combination), "
            "'rss_image' returns 1-ch RSS magnitude image (applies IFFT then RSS for "
            "k-space inputs; identity for image inputs). 'rss' and 'magnitude' declare "
            "that the source is ALREADY combined and mount no transform -- see #2093."
        ),
    )

    num_virtual_coils: int = Field(
        default=4,
        ge=1,
        description="Number of virtual coils for SVD compression. Only used when coil_processing_mode='svd'. Determines in_channels = 2 * num_virtual_coils.",
    )

    svd_calibration_lines: int | None = Field(
        default=None,
        ge=1,
        description="Central k-space rows (along H) used to estimate the SVD coil-compression basis. None (default) uses the full FoV. Only used when coil_processing_mode='svd'. Set via physics.coil_processing.compression.calibration_lines.",
    )

    whitening: CoilWhiteningConfigSchema = Field(default_factory=CoilWhiteningConfigSchema)

    dropout: CoilDropoutConfigSchema = Field(default_factory=CoilDropoutConfigSchema)

    eval_keep: list[int] | None = Field(
        default=None,
        description=(
            "Physical coils kept at validation and predict; the others are zeroed in every "
            "coil-carrying key before whitening (coil_subset). null keeps every coil. Indices "
            "are unique and >= 0; one at or above the served coil count raises at apply time. "
            "Requires a coil_agnostic backbone."
        ),
    )

    eval_keep_reference: Literal["full", "subset"] = Field(
        default="full",
        description=(
            "What an eval_keep pass is scored against. 'full': the input drops coils, and the "
            "image metrics (main, zero-filled and measured-map families) score against the "
            "full-coil target (all coils combined with maps estimated from it; the prediction's "
            "kept coils with the same maps, coverage-normalised), on the pixels the kept coils "
            "cover (val_kept_coverage_fraction), normalised over that support (mse, nmse, "
            "psnr, ssim only), for every eval_keep row including all coils. "
            "The loss, the per-coil k-space metrics, the held-out judge and the "
            "measurement-aware functionals stay on the kept coils. 'subset': every metric "
            "scores against the target masked to the kept coils. Read only with eval_keep."
        ),
    )

    keep_measurement: Literal["off", "validation", "acquired"] = Field(
        default="off",
        description=(
            "processing_mode: rss_image with the loader's Cartesian mask only. 'validation' "
            "keeps the measurement beside the combined image on the validation batch: "
            "`measured_kspace` (the masked multi-coil k-space y), `mask`, and "
            "`sensitivity_complex` (complex ESPIRiT maps read from data.coil_maps_root), with "
            "`measurement_grid` naming the acquisition grid, so y = mask * fft2c(maps * x) "
            "there. The training batch is unchanged. Needs dataset_type: kspace and "
            "data.coil_maps_root with coil_maps_missing: raise, and no k-space log scaling; "
            "the store must hold every validation scan (and the test scans of a held-out "
            "pass or a retrospective infer). A map ACS window wider than the mask's centre "
            "band raises at load. 'acquired' is not declared: infer with "
            "data.modes.infer.input_sampling: acquired sets it on its copy, so y is the "
            "file's k-space and the mask its acquired phase-encode lines (no loader mask)."
        ),
    )

    @field_validator("keep_measurement")
    @classmethod
    def _acquired_is_the_inference_copy_s(cls, value: str) -> str:
        if value == "acquired":
            raise ValueError(
                "data.coils.keep_measurement: acquired is set by the inference copy for "
                "data.modes.infer.input_sampling: acquired; declare keep_measurement: validation."
            )
        return value

    @field_validator("eval_keep")
    @classmethod
    def _eval_keep_is_a_coil_set(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return value
        if not value:
            raise ValueError("data.coils.eval_keep must name at least one coil, or be null.")
        if any(isinstance(i, bool) or i < 0 for i in value) or len(set(value)) != len(value):
            raise ValueError(
                f"data.coils.eval_keep must list unique coil indices >= 0, got {value}."
            )
        return value

    @model_validator(mode="after")
    def _coil_subset_keeps_physical_coils(self) -> "CoilsConfigSchema":
        if "min_coils" in self.dropout.model_fields_set and self.dropout.probability == 0:
            raise ValueError(
                "data.coils.dropout.min_coils is read only with dropout.probability > 0."
            )
        if "eval_keep_reference" in self.model_fields_set and self.eval_keep is None:
            raise ValueError("data.coils.eval_keep_reference is read only with eval_keep.")
        if SUBSET_ON_COMBINED_COILS in coil_basis_refusals(block_facts(self)):
            raise ValueError(
                "data.coils.dropout and data.coils.eval_keep drop physical coils; "
                f"processing_mode={self.processing_mode!r} combines or compresses them first. "
                "Set processing_mode: none."
            )
        return self

    def subsets_coils(self) -> bool:
        """Whether coil dropout or ``eval_keep`` is declared."""
        return self.dropout.probability > 0 or self.eval_keep is not None

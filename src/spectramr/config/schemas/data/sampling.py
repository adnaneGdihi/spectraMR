"""Data sampling block."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class DataSamplingConfigSchema(BaseModel):
    """How samples are DRAWN from a volume, before anything is done to them.

    The TorchIO queue's three knobs finally sit together: ``patch_size`` is what
    a sample IS, ``samples_per_volume`` is how many are taken per subject per
    epoch, and ``queue_length`` is the RAM buffer holding them. Tuning one blind
    to the others is how a queue build comes to dominate a smoke run's wallclock.

    ``patch_size`` is also the most overloaded name in the repo -- ~134 model
    attributes (ViT/MAE/SwinIR patch embedding) share the spelling and mean
    something entirely different. Inside ``sampling:`` it is unambiguous, which
    is most of the point. Note ``ModeSamplerSchema`` carries its OWN
    ``samples_per_volume``/``queue_length`` (defaults 4/100) for the v6.1 mode
    vocabulary; these are the ``data:``-level ones (8/200) and the two are
    genuinely different fields.

    ``phase_encode_axis`` is deliberately NOT here. Nothing reads it from the
    config: ``FMRIVolumeDataset`` takes it as a constructor argument with its own
    default and is selected by no ``dataset_type`` (already noted in
    ``data/axis_exposure.py``), and ``epi_forward`` takes it as a
    function parameter. Two arms declare it and it does nothing -- the same call
    as ``use_async_dataloader``, ``data.test_split`` and
    ``data.return_image_domain``.

    ``modes`` stays put; it was already a nested block.
    """

    model_config = _DATA_SUBBLOCK

    patch_size: Literal["auto"] | tuple[int, int, int] | tuple[int, int] = Field(
        default=(320, 320, 1),
        description=(
            "Input tensor shape (H, W, D). D=1 for 2D training, D>1 for 3D. 'auto' picks "
            "the largest 2-D in-plane size, a multiple of 16 up to the slice, whose measured "
            "training-step memory fits the GPU budget scaled by "
            "(1 - optimization.memory.safety_margin); the run's patch plan records it. On a "
            "digital-twin arm a size below the slice is cropped after the twin."
        ),
    )
    slice_size: tuple[int, int] | None = Field(
        default=None,
        description=(
            "In-plane size (H, W) of the largest acquired slice. Read when the data "
            "records carry no shape (oracle_bssfp, self-indexed datasets) and a "
            "digital-twin arm or patch_size: auto needs the slice; with shapes, the "
            "largest recorded slice is used and a declared value must equal it."
        ),
    )
    kspace_truncation: tuple[int, int] | None = Field(
        default=None,
        description=(
            "(H, W), the order and axes of patch_size and slice_size: keep the centre H x W of "
            "every subject's k-space, so the field of view is unchanged and the resolution lower. The first spatial step of the transform "
            "chain, before the acquired-extent stamp, so that matrix is the acquisition's "
            "native size. K-space images are cropped; image-domain images (and fields, coil "
            "maps) are Fourier-resampled to it. Raises if it exceeds a subject's in-plane size."
        ),
    )
    samples_per_volume: int = Field(
        default=8,
        ge=1,
        description="How many random patches to extract per subject per epoch.",
    )
    queue_length: int = Field(
        default=200,
        ge=1,
        description="TorchIO patch queue buffer size (RAM vs CPU balance).",
    )
    enable_slab_mode: bool = Field(
        default=False,
        description="Enable 2.5D slab collation: Flattens input depth to channels [B, C*D, H, W] and keeps middle target slice.",
    )
    enable_slice_2d: bool = Field(
        default=False,
        description=(
            "Per-slice 2D sampling for volumetric paired NIfTI "
            "(``dataset_type: nifti_paired``): expose each axial slice of a 3D "
            "[C,H,W,D] volume as one training sample (a depth-1 [C,H,W,1] "
            "subject; the collation depth-squeeze then yields [B,C,H,W]). This "
            "lets a 2D AutoencoderKL/VAE (``spatial_dims: 2``) consume 3D HF "
            "volumes without a conv2d shape crash, and keeps ``batch_size: 1`` "
            "gradient-light (one slice, not a whole 156-slice volume → no OOM). "
            "A D-deep volume expands to D samples. No-op for non-paired / "
            "already-2D data."
        ),
    )
    val_whole_volume: bool = Field(
        default=False,
        description=(
            "With enable_slice_2d, training samples stay depth windows and validation and "
            "test items are whole volumes of any depth. Raises without enable_slice_2d or "
            "outside the nifti, nifti_paired and dicom dataset types."
        ),
    )

    group_balanced: bool = Field(
        default=False,
        description=(
            "Draw training items with probability inverse to the size of their "
            "data.groups group (with replacement, seeded by run.seed + epoch), so every "
            "group carries equal mass and a batch mixes groups. Needs a non-empty "
            "data.groups.required_axes; applied on the whole-slice route only, and the patch "
            "queue route raises. False keeps the uniform shuffle."
        ),
    )

    num_synthetic_samples: int = Field(
        default=10,
        ge=1,
        description="Number of synthetic samples to generate when dataset is empty (fallback for testing)",
    )

    @field_validator("kspace_truncation")
    @classmethod
    def _check_kspace_truncation(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        if v is not None and min(v) < 1:
            raise ValueError(f"kspace_truncation must be two positive integers, got {list(v)}")
        return v

    @field_validator("patch_size")
    @classmethod
    def validate_patch_size(cls, v: str | tuple[int, ...]) -> str | tuple[int, int, int]:
        """Normalize patch_size to 3D tuple (H, W, D); ``'auto'`` passes through."""
        if isinstance(v, str):
            return v  # the Literal["auto"] type has admitted only "auto"
        if len(v) == 2:
            return (int(v[0]), int(v[1]), 1)
        if len(v) == 3:
            return (int(v[0]), int(v[1]), int(v[2]))
        raise ValueError("patch_size must be a tuple of 2 or 3 integers")

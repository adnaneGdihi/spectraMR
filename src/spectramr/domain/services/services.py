"""The co-registration protocol that ``infrastructure.services.CoRegistrationService`` satisfies."""

from typing import Any, Protocol


class ICoRegistrationService(Protocol):
    """Protocol for co-registration service."""

    def register_images(
        self,
        fixed_image_path: str,
        moving_image_path: str,
        output_path: str,
        transform_type: str = "affine",
    ) -> dict[str, Any]:
        """Register moving image to fixed image coordinate system."""
        ...

    def apply_transform(
        self,
        input_image_path: str,
        transform_path: str,
        output_path: str,
        reference_image_path: str | None = None,
    ) -> dict[str, Any]:
        """Apply transformation to an image."""
        ...

    def multi_modal_registration(
        self,
        images: dict[str, str],
        reference_key: str,
        output_dir: str,
        registration_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register multiple images with different modalities."""
        ...

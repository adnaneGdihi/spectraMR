"""``model.model_kwargs.joint_images`` and the scan whose images it joins."""

from __future__ import annotations

from typing import Any

__all__ = ["JOINT_IMAGE_MODELS", "joint_images_of", "refuse_wrong_joint_images"]

#: The models that read ``joint_images``.
JOINT_IMAGE_MODELS = ("classical_recon", "unrolled_reconstruction")


def joint_images_of(model: Any) -> int | None:
    """The images the ``model`` block joins; ``None`` when it takes each alone."""
    if getattr(model, "model_type", None) not in JOINT_IMAGE_MODELS:
        return None
    return (getattr(model, "model_kwargs", None) or {}).get("joint_images")


def refuse_wrong_joint_images(settings: Any) -> None:
    """Raise unless ``joint_images`` counts the images of the scan the loader folds into the batch.

    Any other divisor of the batch would run and join images of different patients.
    """
    joint = joint_images_of(settings.model)
    if joint is None:
        return
    twin = getattr(settings.data, "scanner_twin", None)
    held = getattr(twin, "saturation", None) or getattr(twin, "quantity", None)
    scan = getattr(held, "scan", None)
    if scan is None or settings.data.domain.output != "kspace":
        raise ValueError(
            "model.model_kwargs.joint_images joins the images of one scan, which only "
            "data.scanner_twin item: saturation or quantity with data.domain.output: kspace delivers"
        )
    if joint != scan.images:
        raise ValueError(
            f"model.model_kwargs.joint_images: {joint} is not the {scan.images} images of "
            f"data.scanner_twin.{twin.item}.scan"
        )

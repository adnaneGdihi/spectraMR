"""Static mask generation: the generator class and its factory."""

from .generator import MaskGenerator


def create_mask_generator(seed: int | None = None) -> MaskGenerator:
    """Factory function to create mask generator."""
    return MaskGenerator(seed)


__all__ = ["MaskGenerator", "create_mask_generator"]

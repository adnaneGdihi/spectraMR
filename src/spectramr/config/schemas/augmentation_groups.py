"""The ``data.augmentation.transforms`` OneOf groups: which augmentations a group may name."""

from pydantic import BaseModel, Field, model_validator

#: The built augmentation (class name) a ``transforms`` group may name, and the flag that builds it.
AUGMENTATION_MEMBER_FLAGS: dict[str, str] = {
    "RandomFlip": "enable_flip",
    "RandomAffine": "enable_rotation",
    "RandomElasticDeformation": "enable_elastic_deformation",
    "RandomGamma": "enable_gamma",
    "RandomBrightness": "enable_brightness",
    "RandomContrast": "enable_contrast",
    "RandomNoise": "enable_noise",
    "RandomBiasField": "enable_bias_field",
    "RandomRicianNoise": "enable_rician_noise",
    "RandomMotionBlur": "enable_motion_blur",
    "RandomBlur": "enable_blur",
    "RandomGhosting": "enable_ghosting",
    "RandomSpike": "enable_spike",
    "RandomAnisotropy": "enable_anisotropy",
    "RandomB0Distortion": "enable_b0_distortion",
}


class OneOfGroupSchema(BaseModel):
    """A named group of enabled augmentations of which one is drawn per sample."""

    model_config = {"extra": "forbid", "frozen": True}

    members: dict[str, float] = Field(
        description="Augmentation class name -> positive weight; at least two, each enabled.",
    )

    @model_validator(mode="after")
    def _members_are_known_and_weighted(self) -> "OneOfGroupSchema":
        unknown = sorted(set(self.members) - set(AUGMENTATION_MEMBER_FLAGS))
        if unknown:
            raise ValueError(
                f"unknown augmentation member(s) {unknown}; known: "
                f"{sorted(AUGMENTATION_MEMBER_FLAGS)}"
            )
        if len(self.members) < 2:
            raise ValueError("a group needs at least two members")
        if any(w <= 0 for w in self.members.values()):
            raise ValueError(f"member weights must be positive, got {self.members}")
        return self


__all__ = ["AUGMENTATION_MEMBER_FLAGS", "OneOfGroupSchema"]

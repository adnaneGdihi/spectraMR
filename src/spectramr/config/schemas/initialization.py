"""``model.initialization``: the weight-initialisation scheme applied after construction.

The scheme names an entry of
:data:`spectramr.models.initialization.schemes.INIT_SCHEME_REGISTRY`;
:func:`spectramr.models.initialization.initialize_weights` applies it to the generator
before any checkpoint or EMA restore. ``scheme: default`` (and an absent block) leaves
every module's own initialisation untouched.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

__all__ = ["InitializationConfigSchema"]

Nonlinearity = Literal["linear", "relu", "leaky_relu", "tanh", "sigmoid", "selu"]


class InitializationConfigSchema(BaseModel):
    """Which scheme re-initialises the generator's Conv/Linear weights, and how."""

    model_config = {"extra": "forbid", "frozen": True}

    scheme: str = Field(
        default="default",
        description="Registered scheme name (INIT_SCHEME_REGISTRY). 'default' writes nothing.",
    )
    nonlinearity: Nonlinearity | None = Field(
        default=None,
        description="Gain via nn.init.calculate_gain; required by kaiming_*, xavier_*, orthogonal.",
    )
    negative_slope: float | None = Field(
        default=None,
        ge=0.0,
        description="calculate_gain parameter; required with leaky_relu, refused otherwise.",
    )
    mode: Literal["fan_in", "fan_out"] = Field(
        default="fan_in",
        description=(
            "kaiming_* only. Fans follow torch.nn.init: a ConvTranspose weight's fan_in is "
            "out_channels/groups * prod(kernel), a grouped conv's is in_channels/groups * prod(kernel)."
        ),
    )
    std: float = Field(
        default=0.02,
        gt=0.0,
        le=0.5,
        description=(
            "trunc_normal only. Draws are truncated at the absolute bounds [-2, 2], not +-2*std; "
            "std <= 0.5 keeps the truncation beyond 4 std, so the drawn std stays std."
        ),
    )
    bias: Literal["zeros", "keep"] = Field(
        default="zeros", description="Zero the re-initialised layers' biases, or keep them."
    )
    targets: tuple[Literal["conv", "linear"], ...] = Field(
        default=("conv", "linear"), description="Layer kinds the scheme re-initialises."
    )

    @field_validator("scheme")
    @classmethod
    def _registered(cls, value: str) -> str:
        from spectramr.models.initialization.schemes import list_init_schemes

        names = list_init_schemes()
        if value not in names:
            raise ValueError(
                f"model.initialization.scheme={value!r} is not registered; "
                f"registered: {sorted(names)}"
            )
        return value

    @field_validator("targets")
    @classmethod
    def _targets_well_formed(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("model.initialization.targets must name at least one layer kind")
        if len(set(value)) != len(value):
            raise ValueError(f"model.initialization.targets has duplicates: {list(value)}")
        return value

    @model_validator(mode="after")
    def _read_set(self) -> InitializationConfigSchema:
        from spectramr.models.initialization.schemes import resolve_init_scheme

        reads = resolve_init_scheme(self.scheme).reads
        fields = type(self).model_fields
        # Differs-from-default, not model_fields_set: a run's resolved-config dump carries every field.
        for name, info in fields.items():
            if name == "scheme" or name in reads:
                continue
            value: Any = getattr(self, name)
            if value != info.default:
                raise ValueError(
                    f"`{name}={value!r}` is not read by scheme `{self.scheme}` "
                    f"(reads: {sorted(reads)}); remove it"
                )
        if "nonlinearity" in reads and self.nonlinearity is None:
            raise ValueError(
                f"model.initialization.scheme={self.scheme!r} needs `nonlinearity` "
                "(one of linear, relu, leaky_relu, tanh, sigmoid, selu); it sets the gain"
            )
        if self.nonlinearity == "leaky_relu" and self.negative_slope is None:
            raise ValueError(
                "nonlinearity='leaky_relu' needs an explicit `negative_slope`; with none the "
                "gain would silently be ReLU's"
            )
        if self.negative_slope is not None and self.nonlinearity != "leaky_relu":
            raise ValueError(
                f"`negative_slope={self.negative_slope}` only applies to "
                f"nonlinearity='leaky_relu', not {self.nonlinearity!r}"
            )
        return self

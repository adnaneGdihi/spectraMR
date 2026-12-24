"""The parameter distributions of an HPO study file: strict spelling, one class per ``dist``."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

_NUM_HINT = "write bounds as YAML numbers (YAML reads `1e-5` as a string; write `1.0e-05`)"


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dist: str

    @property
    def kind(self) -> str:
        return self.dist

    @property
    def choices(self) -> tuple[Any, ...] | None:
        return None


def _order(spec: Any, positive: bool) -> None:
    if spec.low >= spec.high:
        raise ValueError(f"low ({spec.low}) must be below high ({spec.high}); swap or widen them")
    if positive and spec.low <= 0:
        raise ValueError(f"a log distribution needs low > 0, got {spec.low}; raise low above zero")


class _FloatSpec(_Spec):
    low: StrictInt | StrictFloat
    high: StrictInt | StrictFloat

    @field_validator("low", "high", mode="before")
    @classmethod
    def _numbers_only(cls, v: Any) -> Any:
        if isinstance(v, (str, bool)):
            raise ValueError(f"got {v!r}; {_NUM_HINT}")
        return v


class _IntSpec(_Spec):
    low: StrictInt
    high: StrictInt

    @field_validator("low", "high", mode="before")
    @classmethod
    def _ints_only(cls, v: Any) -> Any:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"got {v!r}; an integer distribution takes whole numbers, e.g. 4")
        return v


class Uniform(_FloatSpec):
    dist: Literal["uniform"]

    @model_validator(mode="after")
    def _check(self) -> Uniform:
        _order(self, positive=False)
        return self


class LogUniform(_FloatSpec):
    dist: Literal["loguniform"]

    @model_validator(mode="after")
    def _check(self) -> LogUniform:
        _order(self, positive=True)
        return self


class IntUniform(_IntSpec):
    dist: Literal["int_uniform"]

    @model_validator(mode="after")
    def _check(self) -> IntUniform:
        _order(self, positive=False)
        return self


class IntLogUniform(_IntSpec):
    dist: Literal["int_loguniform"]

    @model_validator(mode="after")
    def _check(self) -> IntLogUniform:
        _order(self, positive=True)
        return self


class Categorical(_Spec):
    dist: Literal["categorical"]
    choices_: list[StrictBool | StrictInt | StrictFloat | StrictStr] = Field(alias="choices")
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    @property
    def choices(self) -> tuple[Any, ...]:
        return tuple(self.choices_)

    @property
    def low(self) -> None:
        return None

    @property
    def high(self) -> None:
        return None

    @model_validator(mode="after")
    def _check(self) -> Categorical:
        if not self.choices_:
            raise ValueError("choices is empty; list at least one value to search")
        if len({type(c) for c in self.choices_}) > 1:
            raise ValueError(
                f"choices mix types {sorted({type(c).__name__ for c in self.choices_})}; "
                "use one type (all numbers, all strings or all booleans)"
            )
        return self


ParameterSpec = Annotated[
    Uniform | LogUniform | IntUniform | IntLogUniform | Categorical, Field(discriminator="dist")
]

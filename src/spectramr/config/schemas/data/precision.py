"""The ``data.precision`` block: the floating precision loaded data is held in."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PrecisionConfigSchema(BaseModel):
    """Precision of loaded data, applied by every reader and kept through the transform chain."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    mode: Literal["single", "double", "half", "header"] = Field(
        default="single",
        description="``single``: float32 / complex64. ``double``: float64 / complex128. "
        "``half``: float16 for real data (complex stays complex64). ``header``: the floating "
        "dtype each file stores. Integer and boolean data are never cast.",
    )

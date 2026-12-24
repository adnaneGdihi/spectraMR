"""Schema of ``inference.adapter_bank`` (SPEC-LIFECYCLE-001 F11), prototype: not mounted anywhere.

The top-level ``adapters:`` key is taken by the shape adapters (``schemas/adapters.py``), so the
bank lives under ``inference``. ``match_on`` names D12 axes; ``AdapterKey`` carries one adapter's
value for each axis. ``None`` on a key axis means the adapter does not constrain that axis.

Cost: host-side, once per inference run.
"""

from collections.abc import Mapping
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.enums import GroupAxis

__all__ = ["ADAPTER_KEY_FIELD", "AdapterBankConfig", "AdapterKey"]

#: The ``AdapterKey`` field that holds each axis; the names follow ``GroupTuple``.
ADAPTER_KEY_FIELD: Mapping[GroupAxis, str] = MappingProxyType(
    {
        GroupAxis.FIELD: "field_strength_t",
        GroupAxis.VENDOR: "vendor",
        GroupAxis.SITE: "site",
        GroupAxis.CONTRAST: "contrast",
        GroupAxis.PATHOLOGY: "pathology",
        GroupAxis.ANATOMY: "anatomy",
    }
)


class AdapterKey(BaseModel):
    """The D12 tuple an adapter checkpoint was trained for (``meta.lifecycle.adapter_key``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_strength_t: float | None = None
    vendor: str | None = None
    site: str | None = None
    contrast: str | None = None
    pathology: str | None = None
    anatomy: str | None = None


class AdapterBankConfig(BaseModel):
    """``inference.adapter_bank``: where the adapters are, what selects one, the explicit escape."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    match_on: list[GroupAxis] = Field(min_length=1)
    override: str | None = None

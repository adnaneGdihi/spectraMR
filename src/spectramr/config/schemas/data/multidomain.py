"""Multi-domain balancing blocks."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DomainBalancingStrategy = Literal[
    "round_robin",  # Alternate batches: src, tgt, src, tgt, ...
    "stratified",  # Each batch contains samples from both domains
    "concat",  # No balancing — just zip the loaders
    "domain_labelled",  # One flat batch from both domains + per-sample domain_label
    "federated_blocks",  # One contiguous block per client per round; per-site validation
]


class DomainConfigSchema(BaseModel):
    """Per-domain manifest / data_root / dataset_type override.

    Used inside :class:`MultiDomainConfigSchema` to declare each domain
    independently. Unspecified fields inherit from the parent
    :class:`DataConfigSchema`.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    name: str = Field(
        ...,
        description="Domain identifier ('source', 'target', 'm4raw', "
        "'fastmri'). Used by site-balancer and strategy code to route batches.",
    )
    data_root: str | None = Field(
        default=None,
        description="Override data_root for this domain. None inherits.",
    )
    index_path: str | None = Field(
        default=None,
        description="Override manifest index path for this domain. None inherits.",
    )
    validation_index_path: str | None = Field(
        default=None,
        description=(
            "Override the validation manifest for this domain. A per-site validation "
            "(balancing 'federated_blocks') needs one per site, or every site is scored "
            "on the parent's pooled split."
        ),
    )
    dataset_type: str | None = Field(
        default=None,
        description="Override dataset_type for this domain. None inherits.",
    )
    weight: float = Field(
        default=1.0,
        gt=0.0,
        description="Relative sampling weight for stratified batching.",
    )


class MultiDomainConfigSchema(BaseModel):
    """Configuration for two-domain training (domain adaptation)."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master switch. When False, the single-loader path is "
        "used (preserves pre-Phase-4e behavior).",
    )
    domains: list[DomainConfigSchema] = Field(
        default_factory=list,
        description="Ordered list of domains. Index 0 = source by convention; "
        "index 1+ = target(s). At least 2 entries required when enabled.",
    )
    balancing: DomainBalancingStrategy = Field(
        default="round_robin",
        description="How to compose batches: round_robin / stratified / concat / domain_labelled.",
    )
    target_supervised: bool = Field(
        default=False,
        description="When True, target loader provides labels (supervised "
        "domain adaptation). When False, target loader emits inputs only.",
    )

    @model_validator(mode="after")
    def validate_domains_when_enabled(self) -> "MultiDomainConfigSchema":
        if self.enabled:
            if len(self.domains) < 2:
                raise ValueError(
                    "multi_domain.enabled=true requires at least 2 entries "
                    f"in multi_domain.domains. Got {len(self.domains)}."
                )
            names = [d.name for d in self.domains]
            if len(set(names)) != len(names):
                raise ValueError(f"multi_domain.domains names must be unique. Got: {names}")
            if self.balancing == "domain_labelled" and len(self.domains) != 2:
                raise ValueError(
                    "multi_domain.balancing='domain_labelled' stamps a binary domain_label "
                    f"and needs exactly 2 domains. Got {len(self.domains)}."
                )
        return self

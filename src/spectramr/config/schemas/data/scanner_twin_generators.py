"""``data.scanner_twin.generators``: which generator shapes each pathology's lesion."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE

if TYPE_CHECKING:
    from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
__all__ = [
    "GENERATORS", "GROWN", "AnalyticGenerator", "FisherKppGenerator", "Generator", "GrowthFieldsSchema",
    "HeterogeneousGenerator", "KanGenerator", "LearnedGenerator", "accepted_generators", "choice_key",
    "listed_generators",
]  # fmt: skip

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
#: Numbers of one curve of ``kan_growth_law``: the base weight and the nine spline weights.
_COEFFICIENTS = 10
#: Pathologies whose lesion a generator may grow from its site, in any anatomy.
_GROWS = frozenset({
    "tumour", "metastases", "stroke", "haemorrhage", "multiple_sclerosis", "white_matter_disease", "infarct",
    "cancer", "breast_cancer", "renal_cancer", "pancreatic_cancer", "endometrial_cancer", "liver_lesion",
    "liver_metastases", "lung_nodule", "vertebral_metastasis", "disc_degeneration", "disc_herniation",
    "cuff_tear", "ligament_tear", "meniscus_tear",
})  # fmt: skip


class AnalyticGenerator(BaseModel):
    """The patient twin's own shapes."""

    model_config = _FROZEN
    name: Literal["analytic"] = "analytic"
    weight: float = Field(1.0, gt=0, description="Share when several generators are listed.")


class _Grown(BaseModel):
    """A lesion grown by a reaction-diffusion equation from the analytic lesion's site."""

    model_config = _FROZEN

    weight: float = Field(1.0, gt=0, description="Share when several generators are listed.")
    days: tuple[float, float] | None = Field(
        None,
        description="Range of the scan day after seeding. Unset: the analytic lesion's size; "
        "180 to 480 where there is none (measured patients).",
    )
    rho_per_day: tuple[float, float] = Field((0.012, 0.012), description="Proliferation rate.")
    d_grey_mm2_per_day: float = Field(0.048, gt=0, description="Cell diffusion in grey matter.")
    white_over_grey: float = Field(
        5.0, gt=0, description="White over grey matter diffusion; other organs use white's."
    )
    visible_density: float = Field(
        0.16, gt=0, lt=1, description="Density at the edge of the lesion mask."
    )

    @field_validator("days", "rho_per_day")
    @classmethod
    def ordered(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and not 0 < value[0] <= value[1]:
            raise ValueError(f"a generator's ranges must be 0 < low <= high: {value}")
        return value

    @model_validator(mode="after")
    def visible_on_every_day(self) -> _Grown:
        # Unbounded white matter dilutes the 2 mm seed most: its linear peak density is
        # 4 exp(rho t) / (4 + 2 D t), smallest at t = 1 / rho - 4 / (2 D).
        if self.days is None:
            return self
        rho = self.rho_per_day[0]
        spread = 2 * self.d_grey_mm2_per_day * max(self.white_over_grey, 1)
        day = min(max(1 / rho - 4.0 / spread, self.days[0]), self.days[1])
        peak = 4.0 * math.exp(min(rho * day, 50.0)) / (4.0 + spread * day)
        if peak < 1.25 * self.visible_density:
            raise ValueError(
                f"generator {getattr(self, 'name', '')}: on day {day:g} the peak density can be "
                f"{peak:.3f}, too close to visible_density {self.visible_density}; raise days or "
                "rho_per_day"
            )
        return self


class FisherKppGenerator(_Grown):
    name: Literal["fisher_kpp"]


class GrowthFieldsSchema(BaseModel):
    """What ``HeterogeneousGrowth`` draws a patient's fields with; lengths in mm."""

    model_config = _FROZEN

    sigma_d: float | None = Field(None, ge=0, description="Spread of log D; unset: 0.663.")
    sigma_r: float | None = Field(None, ge=0, description="Spread of the log rate; unset: 0.828.")
    length_d: float | None = Field(None, gt=0, description="Correlation length of D; unset: 6.99.")
    length_r: float | None = Field(None, gt=0, description="That of the rate; unset: 5.84.")
    sigma_fine: float | None = Field(
        None, ge=0, description="Spread of a second, finer field of the rate; unset: 0."
    )
    length_fine: float | None = Field(None, gt=0, description="Its correlation length; unset: 4.")
    rim: float | None = Field(None, gt=0, lt=1, description="Density at the rim's edge; unset: 0.474.")
    core: float | None = Field(None, gt=0, lt=1, description="At the core's edge; unset: 0.906.")
    satellites: float | None = Field(
        None, ge=0, description="Mean number of further seeds, at most 6 are drawn; unset: 2.2."
    )
    satellite_mm: float | None = Field(
        None, gt=0, description="Their distance, times 0.5 to 1.5; unset: 24.8."
    )
    satellite_amplitude: float | None = Field(
        None, gt=0, le=1, description="Their density at the seed; unset: 0.31."
    )

    def library(self) -> Any:
        """The values as ``spectramr_io.heterogeneous_growth.HeterogeneousGrowth``, which checks them
        against one another."""
        from spectramr.core.native_extension import extension_submodule

        module = extension_submodule(
            "scanner_twin.generators.*.fields", "heterogeneous_growth", ("HeterogeneousGrowth",)
        )
        return module.HeterogeneousGrowth(**self.model_dump(exclude_none=True))


class HeterogeneousGenerator(_Grown):
    """Fisher-KPP with D and rate fields and satellite seeds drawn per patient. The values left unset
    are those of ``spectramr_io.heterogeneous_growth``, fitted to 2-D masks at one time point."""

    name: Literal["heterogeneous"]
    fields: GrowthFieldsSchema | None = Field(
        None, description="The spread of D and of the rate, and the satellites.", json_schema_extra=LATE
    )


class _Weights(_Grown):
    training_people: Literal["record", "unknown"] = Field(
        "record", description="Whom the weights were trained on: the sidecar record, or unknown."
    )
    sha256: str | None = Field(None, description="Expected sha256 of the checkpoint.")


class KanGenerator(_Weights):
    """A law over u, R and D as Kolmogorov-Arnold edge functions (``kan_growth_law``)."""

    name: Literal["kan"]
    checkpoint: str | None = Field(None, description="A trained law; unset: the logistic law.")
    reaction_coefficients: list[float] | None = Field(
        None, description=f"{_COEFFICIENTS} weights of R: base, then the splines."
    )
    diffusion_coefficients: list[float] | None = Field(
        None, description=f"{_COEFFICIENTS} weights of D: base, then the splines."
    )
    coefficient_std: float = Field(
        0.0, ge=0, description="Spread of the weights drawn per patient, added to the above."
    )

    @model_validator(mode="after")
    def one_source_of_the_law(self) -> KanGenerator:
        given = (self.reaction_coefficients, self.diffusion_coefficients)
        for name, row in zip(("reaction", "diffusion"), given, strict=True):
            if row is not None and len(row) != _COEFFICIENTS:
                raise ValueError(f"generator kan: {name}_coefficients needs {_COEFFICIENTS} values")
        if self.checkpoint is not None and (any(given) or self.coefficient_std):
            raise ValueError("generator kan: give a checkpoint or coefficients, not both")
        return self


class LearnedGenerator(_Weights):
    """The fields and levels of a trained prior: ``lesion_growth_prior`` (2-D fields of a brain
    slice on a 2 mm grid) or ``lesion_growth_prior_3d`` (3-D fields, any anatomy and grid)."""

    name: Literal["learned"]
    checkpoint: str = Field(description="A checkpoint of the prior of those dimensions.")
    dimensions: Literal[2, 3] = Field(
        2, description="3: the lesion is grown as a body; needed outside 2-D brain slices."
    )


Generator = Annotated[
    AnalyticGenerator
    | FisherKppGenerator
    | HeterogeneousGenerator
    | KanGenerator
    | LearnedGenerator,
    Field(discriminator="name"),
]
GROWN = ("fisher_kpp", "heterogeneous", "kan", "learned")
GENERATORS = ("analytic", *GROWN)


def accepted_generators(patient_class: str, item: str) -> tuple[str, ...]:
    """The generators ``patient_class`` (anatomy/pathology[/stage]) accepts for ``item``."""
    parts = patient_class.split("/")
    pathology = parts[-1] if parts[1:2] == ["measured"] else parts[1]
    if parts[1:2] == ["measured"]:
        if pathology == "tumour":
            return GROWN[:-1] if item == "course" else GROWN
        # A healthy volunteer: a course grows a tumour in them.
        return GROWN[:-1] if item == "course" else ("analytic",)
    if pathology not in _GROWS:
        return ("analytic",)
    if item != "course":
        return GENERATORS
    # A course of MS draws its own lesions; a network trained at one time point has no time course.
    return ("analytic",) if pathology == "multiple_sclerosis" else GENERATORS[:-1]


def choice_key(keys: list[str], patient_class: str) -> str | None:
    """The longest of ``keys`` that is ``patient_class`` or a prefix of its path."""
    found = [k for k in keys if patient_class == k or patient_class.startswith(f"{k}/")]
    return max(found, key=len, default=None)


def chosen(table: dict[str, Any], patient_class: str) -> tuple[str, Any] | None:
    """The key and the row of ``table`` for ``patient_class``, by :func:`choice_key`."""
    key = choice_key(list(table), patient_class)
    return None if key is None else (key, table[key])


def listed_generators(names: tuple[str, ...]) -> Callable[[Any], list[str]]:
    """The YAML paths of a config's generators that are one of ``names``."""

    def used(config: Any) -> list[str]:
        return [
            f"scanner_twin.generators.{key} {row.name}"
            for key, rows in config.generators.items()
            for row in rows
            if row.name in names
        ]

    return used


def check_generators(config: ScannerTwinConfigSchema) -> None:
    """Every ``generators`` key names a declared class that accepts what is listed under it."""
    grown: list[str] = []
    for key, rows in config.generators.items():
        matched = [p for p in config.patients if choice_key([key], p)]
        names = [r.name for r in rows]
        if "/" not in key or not matched:
            raise ValueError(
                f"scanner_twin.generators.{key}: no patient class of {config.patients} is it or "
                "starts with it (anatomy/pathology[/stage])"
            )
        for row in rows:
            if (fields := getattr(row, "fields", None)) is not None:
                try:
                    fields.library()
                except ValueError as exc:
                    raise ValueError(f"scanner_twin.generators.{key}.fields: {exc}") from exc
        if not rows or len(set(names)) != len(names):
            raise ValueError(f"scanner_twin.generators.{key}: list each generator once")
        for patient in matched:
            if choice_key(list(config.generators), patient) != key:
                continue
            accepted = accepted_generators(patient, config.item)
            if bad := sorted(set(names) - set(accepted)):
                raise ValueError(
                    f"scanner_twin.generators.{key}: {patient!r} (item: {config.item}) does not "
                    f"accept {bad}; it accepts {list(accepted)}"
                )
            grown += [n for n in names if n in GROWN]
    _check_learned(config)
    measured = "brain/measured/tumour" in config.patients
    if config.growth_grid_mm is not None and not (config.item == "course" or measured or grown):
        raise ValueError(
            "growth_grid_mm is read by item: course, brain/measured/tumour and grown generators"
        )


def _check_learned(config: ScannerTwinConfigSchema) -> None:
    """A 2-D prior draws the fields of one brain slice on its own 2 mm grid."""
    # That module reads GROWN of this one.
    from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS

    layers = 1 if config.measured is None else config.measured.layers
    for patient in config.patients:
        key = choice_key(list(config.generators), patient)
        rows = [r for r in config.generators.get(key, ()) if r.name == "learned"]
        if all(r.dimensions == 3 for r in rows):
            continue
        where = f"scanner_twin.generators.{key}: learned with dimensions: 2 on {patient!r}"
        if patient.split("/")[0] != "brain" or ITEM_KINDS[config.item].slab:
            raise ValueError(
                f"{where} (item: {config.item}) draws the fields of one brain slice; a body lesion "
                "and a stack or volume need dimensions: 3"
            )
        if config.growth_grid_mm != 2.0 or (patient.startswith("brain/measured") and layers > 1):
            raise ValueError(f"{where} needs growth_grid_mm: 2.0 and measured layers 1")

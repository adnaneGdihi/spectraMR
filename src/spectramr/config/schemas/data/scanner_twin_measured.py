"""``data.scanner_twin.measured``: whose quantitative maps are scanned, and how their files are laid
out. The one owner of what is known about each published data set of maps."""

from __future__ import annotations

from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["MEASURED_LAYOUTS", "MeasuredLayoutFacts", "MeasuredPatientsSchema", "check_measured"]


class MeasuredLayoutFacts(NamedTuple):
    #: Scanner name to its field strength, T.
    scanners: dict[str, float]
    repeats: tuple[int, ...]
    #: Every person, named alike on every scanner: a set lists people, never single scans.
    people: tuple[str, ...]
    #: ``measured.<option>`` or a scanner name to why it is refused.
    refused: dict[str, str]


#: ``measured.layout``; the reader of each is registered in ``data/plane/datasets/_measured_layouts.py``.
MEASURED_LAYOUTS: dict[str, MeasuredLayoutFacts] = {
    "cambridge_mrf": MeasuredLayoutFacts(
        {"3T_SiteA": 3.0, "1_5T_SiteA": 1.5, "1_5T_SiteB": 1.5, "1_5T_SiteWB": 1.5},
        (1, 2),
        tuple(f"Sub{i}" for i in range(1, 10)),
        {
            "3T_SiteB": "the published folder repeats the files of 1_5T_SiteB byte for byte, so its "
            "maps are 1.5 T maps under a 3 T name",
            "adc": "the data set has no diffusion scan",
        },
    ),
    "zenodo_8234101": MeasuredLayoutFacts(
        {"scanner_1": 3.0, "scanner_2": 3.0, "scanner_3": 3.0},
        (1, 2),
        tuple(f"sub_{i:02d}" for i in range(1, 6)),
        {
            "adc": "its ADC maps are on another grid than the T1, T2 and M0 maps and are not registered"
        },
    ),
}


class MeasuredPatientsSchema(BaseModel):
    """Measured T1, T2 and M0 volumes of real volunteers, the patients of ``brain/measured*``."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    pattern: str | None = Field(
        None,
        description="Path of one map with {volunteer} and {map} (T1, T2, M0); * may match one "
        "file. The maps are taken as T1 and T2 in seconds on right-anterior-superior axes.",
    )
    layout: str | None = Field(
        None,
        description="A known data set instead of a pattern, whose units, axes and voxel size its "
        "reader states and checks: cambridge_mrf or zenodo_8234101.",
    )
    root: str | None = Field(None, description="Folder of the layout's extracted files.")
    scanners: list[str] | None = Field(
        None,
        min_length=1,
        description="The layout's scanners; a patient is drawn from one of them.",
    )
    repeat: int | None = Field(None, description="Which of the layout's repeat scans is read.")
    field_t: float = Field(gt=0, description="Field strength the maps were measured at.")
    train: list[str] = Field(min_length=1, description="Volunteers of the training set.")
    probe: list[str] = Field(min_length=1, description="Volunteers the controller is scored on.")
    heldout: list[str] = Field(min_length=1, description="Volunteers scored once after training.")
    slices: tuple[int, int] = Field(
        description="First and last axial slice a patient is drawn from."
    )
    slice_mm: float = Field(5.0, gt=0, description="Slice thickness played by the sequence.")
    layers: int = Field(
        1, ge=1, description="Source slices averaged as signals; above 1 they must fill slice_mm."
    )
    adc: bool = Field(
        False, description="Read a measured ADC map (mm^2/s) too, instead of a value per tissue."
    )

    @model_validator(mode="after")
    def validate_volunteers(self) -> MeasuredPatientsSchema:
        named = [*self.train, *self.probe, *self.heldout]
        if repeated := sorted({v for v in named if named.count(v) > 1}):
            raise ValueError(f"scanner_twin.measured: {repeated} is in more than one patient set")
        self._check_source()
        if not 0 <= self.slices[0] <= self.slices[1]:
            raise ValueError(
                f"scanner_twin.measured.slices must be 0 <= first <= last: {self.slices}"
            )
        if self.layers > self.slices[1] - self.slices[0] + 1:
            raise ValueError(
                f"scanner_twin.measured.layers {self.layers} exceeds the slices {self.slices}"
            )
        return self

    def _check_source(self) -> None:
        """Either a pattern, or a layout with its folder, scanners and repeat."""
        where = "scanner_twin.measured"
        if (self.pattern is None) == (self.layout is None):
            raise ValueError(f"{where} needs a pattern or a layout, and not both")
        of_layout = {"root": self.root, "scanners": self.scanners, "repeat": self.repeat}
        if self.pattern is not None:
            if missing := [k for k in ("{volunteer}", "{map}") if k not in self.pattern]:
                raise ValueError(f"{where}.pattern lacks {missing}")
            if unread := sorted(k for k, v in of_layout.items() if v is not None):
                raise ValueError(f"{where}: {unread} is read with a layout, not with a pattern")
            return
        if (facts := MEASURED_LAYOUTS.get(str(self.layout))) is None:
            raise ValueError(
                f"{where}.layout {self.layout!r} is not one of {sorted(MEASURED_LAYOUTS)}"
            )
        if absent := sorted(k for k, v in of_layout.items() if v is None):
            raise ValueError(f"{where}.layout {self.layout} needs {absent}")
        if unknown := sorted({*self.train, *self.probe, *self.heldout} - set(facts.people)):
            raise ValueError(f"{where}: {self.layout} has no people {unknown}: {facts.people}")
        if self.adc and "adc" in facts.refused:
            raise ValueError(f"{where}.adc: not with {self.layout}: {facts.refused['adc']}")
        scanners = self.scanners or []
        for name in scanners:
            if name in facts.refused:
                raise ValueError(f"{where}.scanners: {name}: {facts.refused[name]}")
            if name not in facts.scanners:
                raise ValueError(
                    f"{where}.scanners: {self.layout} has no {name!r}; known: {sorted(facts.scanners)}"
                )
            if facts.scanners[name] != self.field_t:
                raise ValueError(
                    f"{where}.field_t {self.field_t:g}: {name} measured at {facts.scanners[name]:g} T"
                )
        if len(set(scanners)) != len(scanners):
            raise ValueError(f"{where}.scanners repeats a scanner: {scanners}")
        if self.repeat not in facts.repeats:
            raise ValueError(f"{where}.repeat {self.repeat} is not one of {facts.repeats}")


def check_measured(config: Any) -> None:
    """The block and its classes go together, at one field strength."""
    uses = any(p.split("/")[1:2] == ["measured"] for p in config.patients)
    if uses != (config.measured is not None):
        raise ValueError(
            "scanner_twin.measured is read by the brain/measured classes: declare both or neither"
        )
    if config.measured is not None:
        fields = {config.field_t, *(s.field_t or config.field_t for s in config.scanners.values())}
        if fields != {config.measured.field_t}:
            raise ValueError(
                f"scanner_twin.field_t {sorted(fields)} differs from measured.field_t "
                f"{config.measured.field_t}: T1 and T2 hold at the field they were measured at"
            )

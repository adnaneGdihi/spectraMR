"""The person of the classes ``connected_body/*``: one body from head to pelvis, cut in the plane of
``data.scanner_twin.connected_body``. ``spectramr_io`` draws it. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_connected_body import (
    BODY,
    BODY_CLASSES,
    body_sex,
)
from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, drawn_fields
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec, with_patient_options
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["BodyCut", "body_facts", "body_sample", "body_spec", "render_cut", "require_body"]


def _library() -> Any:
    return part(BODY, BODY, ("Body", "render_body", "STATIONS", "INSTEAD"))


def body_spec(config: Any, seed: int, *, healthy: bool) -> Any:
    """The library's ``Body`` of the person ``seed``: every anatomy with the options of ``config``, as the
    library draws it where that is None."""
    library, patients = _library(), part(BODY, "patient_twin", ("PatientSpec",))
    if config is None:
        return library.Body(seed)
    placed = {s.anatomy: f"{s.anatomy}/healthy" for s in library.STATIONS}
    for name in config.connected_body.parts:
        anatomy = class_row(name)[0]
        anatomy = library.INSTEAD[anatomy][0] if anatomy in library.INSTEAD else anatomy
        if anatomy not in placed:
            raise ValueError(f"scanner_twin.{BODY}.parts: {name!r} has no place in {list(placed)}")
        placed[anatomy] = name
    if (options := config.patient_options) is not None:  # One sex for all parts of the person.
        options = options.model_copy(update={"sex": body_sex(config)})
        config = config.model_copy(update={"patient_options": options})
    parts = []
    for name in placed.values():
        anatomy, pathology, stage = class_row(name)
        spec = patients.PatientSpec(anatomy, pathology, seed, stage=stage)
        spec = with_patient_options(config, spec, name)
        parts.append(healthy_spec(spec) if healthy else spec)
    return library.Body(seed, tuple(parts))


def render_cut(config: Any, body: Any, **grid: Any) -> list[Any]:
    """The slices of ``body`` in the plane of the config; ``grid`` as ``render_body`` takes it."""
    row = config.connected_body
    maps = _library().render_body(body, plane=row.plane, centre_mm=row.centre_mm, **grid)
    # ``slice_z_mm`` is what a neighbouring slice is told apart by.
    return [
        replace(m, record={**m.record, "slice_z_mm": m.record["volume"]["offset_mm"]}) for m in maps
    ]


@dataclass(frozen=True)
class BodyCut:
    """One person as a scanner keeps it, so that a phase of its motion is the same person again."""

    config: Any
    body: Any
    key: str
    #: ``matrix``, ``fov_mm``, ``field_t`` and ``device``.
    grid: dict[str, Any]
    slice_mm: float = ANATOMIES[BODY].slice_mm

    @classmethod
    def of(
        cls, config: Any, key: str, patient_class: str, seed: int, field_t: float, device: Any
    ) -> BodyCut:
        """The person ``seed`` of ``patient_class``."""
        body = body_spec(config, seed, healthy=patient_class == f"{BODY}/healthy")
        grid = {"matrix": config.matrix, "fov_mm": config.fov_mm[BODY], "field_t": field_t}
        return cls(config, body, key, grid | {"device": device})

    def layers(
        self, count: int, slice_mm: float, phase: tuple[float, float] = (0.0, 0.0)
    ) -> list[Any]:
        """``count`` slices across the plane, the middle one through its centre, at ``phase``."""
        maps = render_cut(
            self.config, self.body, slices=count, slice_mm=slice_mm, phase=phase, **self.grid
        )
        return [replace(m, record={**m.record, "lesion_volume": self.key}) for m in maps]


def body_sample(config: Any, patient_class: str, field_t: float) -> Any:
    """The maps of one person of ``patient_class``, for what is asked before any scan."""
    body = body_spec(config, 0, healthy=patient_class == f"{BODY}/healthy")
    grid = {"matrix": config.matrix, "fov_mm": config.fov_mm[BODY], "field_t": field_t}
    return render_cut(config, body, **grid)[0]


def require_body(config: Any) -> None:
    """Draw one person of each class at every field of the run: the library owns what a body holds."""
    for name in config.patients:
        for field_t in drawn_fields(config) if name in BODY_CLASSES else ():
            try:
                maps = body_sample(config, name, field_t)
            except ValueError as exc:
                raise ValueError(
                    f"scanner_twin.{BODY} {config.connected_body} cannot be rendered at {field_t:g} T: {exc}"
                ) from exc
            if not bool((maps.pd > 0).any()):
                raise ValueError(
                    f"scanner_twin.{BODY}: the plane {config.connected_body} misses the body"
                )


def body_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the option; empty without it."""
    if (row := config.connected_body) is None:
        return {}
    return {
        BODY: {
            **row.model_dump(mode="json"),
            "stations_mm": {
                s.anatomy: s.at_mm for s in body_spec(config, 0, healthy=False).stations
            },
            "ASSUMED": "the heights of the anatomies, and the shape of the body between them",
        }
    }

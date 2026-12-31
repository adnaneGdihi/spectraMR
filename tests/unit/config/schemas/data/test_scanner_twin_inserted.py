"""``data.scanner_twin.inserted_lesions``: which class takes which lesion, and where it lies."""

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_inserted import (
    HOSTS,
    InsertedLesionSchema,
    check_inserted_lesions,
    inserted_row,
)

MS = {"kind": "ms_lesion", "radius_mm": [2, 5]}


def _scan(labels, **row):
    """A config of scanned brains, whose files the check does not read."""
    rows = {"brain": InsertedLesionSchema(**(MS | row))}
    scan = SimpleNamespace(object="labels" if labels else "frozen", labels=labels)
    return SimpleNamespace(patients=["brain/scan"], inserted_lesions=rows, scan=scan)


def test_the_kinds_are_those_of_the_library():
    assert set(HOSTS) == set(pytest.importorskip("spectramr_io.lesion_insert").KINDS)


def test_the_longest_key_of_a_class_is_its_lesion():
    config = ScannerTwinConfigSchema(
        patients=["brain/healthy", "brain/tumour", "knee/healthy"],
        inserted_lesions={"brain": MS, "brain/tumour": MS | {"kind": "oedema"}},
    )
    kinds = [row and row.kind for p in config.patients if (row := inserted_row(config, p)) or True]
    assert kinds == ["ms_lesion", "oedema", None]


def test_a_scanned_person_needs_labels_with_the_tissue():
    labels = SimpleNamespace(names=None, order=["csf", "white_matter"])
    check_inserted_lesions(_scan(labels))
    with pytest.raises(ValueError, match=r"scan.object: frozen.* label none"):
        check_inserted_lesions(_scan(None))
    with pytest.raises(ValueError, match="label none"):
        check_inserted_lesions(_scan(labels, kind="stroke_acute", tissues=["deep_grey"]))

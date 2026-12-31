"""The record beside an item: what is written comes back, and a malformed one is named."""

from __future__ import annotations

import json

import numpy as np
import pytest

from spectramr.data.index.solver_items_record import (
    Reference,
    SolverItem,
    read_item,
    record_path,
    repeats,
    write_item,
)


def _write(root):
    return write_item(
        root,
        "item",
        np.ones((3, 4, 5)),
        domain="image",
        axes=["echo", "row", "column"],
        unit="a.u.",
        holds="magnitude",
        simulated=True,
        arrays={"te": (np.arange(3.0), "ms"), "design": (np.ones((3, 2)), ["a", "b"], "signed")},
        references={
            "t2": (np.ones((4, 5)), "ms"),
            "second": (np.ones((4, 5)), "", "coefficients", (0, 1)),
        },
        valid=np.ones((4, 5)),
        parameters={"dt": 1e-3},
        image_shape=(4, 5),
    )


def test_what_is_written_is_read(tmp_path) -> None:
    item, files, values = read_item(_write(tmp_path))
    assert item == SolverItem(
        True,
        "image",
        ("echo", "row", "column"),
        "a.u.",
        "magnitude",
        {"te": "ms", "design": ("a", "b")},
        {"t2": Reference("ms", "t2"), "second": Reference("", "coefficients", (0, 1))},
        True,
        {"dt": 1e-3},
        (4, 5),
        {"design": "signed"},
    )
    assert set(files) == {
        "arrays/te",
        "arrays/design",
        "references/t2",
        "references/second",
        "valid",
    }
    assert values == {} and np.load(files["arrays/te"]).tolist() == [0, 1, 2]


def test_the_text_a_batch_carries_is_the_item(tmp_path) -> None:
    item, _, _ = read_item(_write(tmp_path))
    assert SolverItem.loads(item.dumps()) == item


def test_an_array_may_be_written_out(tmp_path) -> None:
    path = _write(tmp_path)
    raw = json.loads(record_path(path).read_text())
    raw["arrays"]["te"] = {"values": [1, 2, 3], "unit": "ms"}
    record_path(path).write_text(json.dumps(raw))
    _, files, values = read_item(path)
    assert values == {"te": [1, 2, 3]} and "arrays/te" not in files


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda r: r.pop("simulated"), "states no"),
        (lambda r: r.update(simulated="yes"), "simulated is true or false"),
        (lambda r: r.update(solver_item=2), "solver_item is 2"),
        (lambda r: r.update(extra={}), "unknown key"),
        (lambda r: r["data"].update(axes=["row", "row", "column"]), "names each axis once"),
        (lambda r: r["data"].update(domain="hybrid"), "data.domain is one of"),
        (lambda r: r["data"].update(holds="real"), "data.holds is one of"),
        (lambda r: r["data"].update(unit=""), "data.unit is a text"),
        (lambda r: r["arrays"]["te"].pop("unit"), "states no"),
        (lambda r: r["arrays"]["te"].update(unit=3), "unit is a text"),
        (lambda r: r["arrays"]["te"].update(values=[1]), "either a file or its values"),
        (lambda r: r["arrays"]["te"].update(holds="real"), "holds is one of"),
        (lambda r: r["references"]["t2"].update(unit=3), "unit is a text"),
        (lambda r: r["references"]["t2"].update(select=[0]), "select is"),
        (lambda r: r.update(references={}), "nothing to score"),
        (lambda r: r.update(image_shape=[4]), "image_shape is"),
    ],
)
def test_planted_a_malformed_record_is_named(tmp_path, change, says) -> None:
    path = _write(tmp_path)
    raw = json.loads(record_path(path).read_text())
    change(raw)
    record_path(path).write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=says):
        read_item(path)


def test_planted_a_data_file_without_its_record_raises(tmp_path) -> None:
    path = _write(tmp_path)
    record_path(path).unlink()
    with pytest.raises(ValueError, match="has no record"):
        read_item(path)


def test_a_repeated_parameter_is_compared_by_value() -> None:
    assert repeats(1e-3, 0.001) and repeats("magnitude", "magnitude") and repeats(3, 3.0)
    assert not repeats(1e-3, 1.1e-3) and not repeats(True, 0) and not repeats(1.0, None)

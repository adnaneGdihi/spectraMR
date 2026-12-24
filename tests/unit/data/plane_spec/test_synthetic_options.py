"""The synthetic route's derivation: the instantiator's split and draws, the spec's dataset items,
the options the plane shell passes, and the family's declared options."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane_spec import build
from spectramr.data.plane_spec.synthetic_options import (
    synthetic_options,
    synthetic_split,
    synthetic_split_options,
)
from spectramr.data.plane.draws import draw_scope
from spectramr.data.precision import PrecisionPlan, precision_options

SINGLE = PrecisionPlan()


class _Data(SimpleNamespace):
    model_fields: ClassVar[dict] = {}


def _data(n, patch):
    return _Data(sampling=SimpleNamespace(num_synthetic_samples=n, patch_size=patch))


@pytest.mark.parametrize(
    ("n", "patch", "want"),
    [
        (10, [6, 5, 2], ((6, 5, 2), range(9), range(9, 10))),
        (20, [8, 8], ((8, 8, 1), range(18), range(18, 20))),
        (1, None, ((64, 64, 1), range(1), range(1))),
    ],
)
def test_the_split_is_the_instantiators(n, patch, want):
    data = _data(n, patch)
    split = synthetic_split(data)
    assert (split["patch"], split["train"], split["val"]) == want
    train, val = DatasetInstantiator._create_synthetic_dataset(data, None, None)
    assert [r["synthetic_seed"] for r in train.split_records()] == list(split["train"])
    assert [r["synthetic_seed"] for r in val.split_records()] == list(split["val"])
    with draw_scope(0, pass_index=0, seed=11):
        assert tuple(train[0]["input"].shape) == (1, *split["patch"])


def test_the_dataset_section_and_the_shell_pass_the_same_options(monkeypatch):
    data = _data(10, [6, 5, 1])
    data.dataset_type = "synthetic"
    monkeypatch.setattr(build, "route_for", lambda d: "synthetic")
    monkeypatch.setattr(build, "plan_for", lambda d: SINGLE)
    monkeypatch.setattr(build, "declares_test_set_in", lambda d: False)
    monkeypatch.setattr(build, "plain", lambda value, where: value)
    train, val = build.datasets_section(SimpleNamespace(data=data))
    want = [("patch", [6, 5, 1]), *precision_options(SINGLE)]
    assert (train["kind"], val["kind"]) == ("synthetic", "synthetic")
    assert train["options"] == val["options"] == dict(want)
    assert synthetic_split_options(data, validation=True, precision=SINGLE) == ("synthetic", want)
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane.datasets import synthetic as shell
    from spectramr.data.precision import active_precision

    passed = []
    fake = SimpleNamespace(DatasetIndex=lambda f, e, o: passed.append((f, e, o)))
    monkeypatch.setattr(shell, "native", fake)
    shell.SyntheticDataset(synthetic_split(data)["val"], (6, 5, 1))
    family, entries, options = passed[0]
    assert (family, options) == ("synthetic", synthetic_options((6, 5, 1), active_precision()))
    assert entries == [("", 9, "synthetic_0009", [], [("file_id", "synthetic_0009")])]


def test_the_served_options_are_the_familys_declared_ones():
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane_spec.validate import plane_table

    row = plane_table()["dataset"]["synthetic"]
    _, options = synthetic_split_options(_data(4, [4, 4, 1]), validation=False, precision=SINGLE)
    assert row["status"] == "served" and {n for n, _ in options} == set(row["options"])

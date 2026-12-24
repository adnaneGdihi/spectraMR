"""The BART route's derivation: the instantiator's refusals (disabled, inert knobs), the options
the shell passes, the spec's dataset items, and the radial source with its head options and its
refusals at spec time."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane_spec import build
from spectramr.data.plane_spec.bart_options import bart_block, bart_options, bart_split
from spectramr.data.precision import PrecisionPlan, precision_options

SINGLE = PrecisionPlan()
DAM = {"readout": 0, "phase": 1, "coil": 3, "flip": 11}


class _Data(SimpleNamespace):
    model_fields: ClassVar[dict] = {}


def _data(**kw):
    return _Data(bart=None if kw.get("off") else BartConfigSchema(enabled=True, **kw))


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"off": True}, "requires data.bart.enabled=true"),
        (
            {
                "bart_dim_map": {"readout": 0, "phase": 1, "echo": 2},
                "b0_from_echo": True,
                "delta_te": 1e-3,
            },
            "b0_from_echo=true with sampling='cartesian'",
        ),
        (
            {"bart_dim_map": DAM, "trajectory_source": "golden_angle"},
            "trajectory_source='golden_angle'",
        ),
        ({"bart_dim_map": DAM, "density_compensation": "radial"}, "density_compensation='radial'"),
        ({"bart_dim_map": DAM, "delta_te": 1e-3}, "delta_te=0.001 without data.bart.b0_from_echo"),
        ({"bart_dim_map": DAM, "b1_nominal_flip_deg": 60.0}, "without data.bart.b1_from_dam"),
    ],
)
def test_the_refusals_are_the_instantiators_and_the_specs(kw, match):
    data = _data(**kw)
    with pytest.raises(ValueError, match=match) as owner:
        DatasetInstantiator._create_bart_dataset(data, None, None)
    with pytest.raises(ValueError) as spec:
        bart_split(data, validation=False, precision=SINGLE)
    assert str(spec.value) == str(owner.value)


def test_the_options_carry_the_dim_map_in_canonical_order():
    block = bart_block(_data(bart_dim_map=DAM, b1_from_dam=True, b1_nominal_flip_deg=60.0))
    assert bart_options(block, SINGLE) == [
        ("role_dims", [3, -1, 11, -1, -1, -1, -1, 0, 1, -1, -1]),
        ("b1_nominal_flip_deg", 60.0),
        *precision_options(SINGLE),
    ]


RADIAL = {
    "bart_dim_map": {"readout": 1, "spoke": 2, "coil": 3, "echo": 6},
    "sampling": "radial",
    "trajectory_source": "golden_angle",
    "density_compensation": "radial",
    "b0_from_echo": True,
    "delta_te": 2.46e-3,
}


def test_a_radial_arm_is_the_radial_source_with_its_head_options():
    family, options = bart_split(_data(**RADIAL), validation=False, precision=SINGLE)
    assert family == "bart_kspace_radial"
    assert options == [
        ("role_dims", [3, 6, -1, -1, -1, -1, -1, 1, -1, -1, 2]),
        ("head.NufftAdjointRecon.density_compensation", "radial"),
        ("head.B0FromEcho.delta_te", 2.46e-3),
        *precision_options(SINGLE),
    ]
    off = {**RADIAL, "b0_from_echo": False, "delta_te": None}
    assert ("head.B0FromEcho.delta_te", None) in bart_split(
        _data(**off), validation=False, precision=SINGLE
    )[1]


@pytest.mark.parametrize(
    ("kw", "exc", "match"),
    [
        ({"trajectory_source": "ismrmrd"}, NotImplementedError, "only 'golden_angle'"),
        ({"density_compensation": "iterative"}, ValueError, "skip the iterative weights"),
        (
            {"bart_dim_map": {**RADIAL["bart_dim_map"], "frame": 5}},
            ValueError,
            r"fails on \['frame'\]",
        ),
        (
            {"bart_dim_map": {"readout": 1, "spoke": 2, "echo": 6}},
            ValueError,
            "a missing coil",
        ),
    ],
)
def test_the_radial_refusals_raise_at_spec_time(kw, exc, match):
    with pytest.raises(exc, match=match):
        bart_split(_data(**{**RADIAL, **kw}), validation=False, precision=SINGLE)


@pytest.mark.parametrize("kw", [{"bart_dim_map": DAM}, RADIAL], ids=["cartesian", "radial"])
def test_an_svd_chain_is_refused_by_name_on_both_bart_sources(kw):
    from spectramr.data.plane_spec.errors import SVD_CHAIN_OWNED_MESSAGE

    data = _data(**kw)
    data.coils = SimpleNamespace(processing_mode="svd", num_virtual_coils=1)
    with pytest.raises(ValueError) as err:
        bart_split(data, validation=False, precision=SINGLE)
    assert str(err.value) == SVD_CHAIN_OWNED_MESSAGE
    data.coils = SimpleNamespace(processing_mode="none", num_virtual_coils=1)
    assert bart_split(data, validation=False, precision=SINGLE)[0] == bart_split(
        _data(**kw), validation=False, precision=SINGLE
    )[0]


def test_a_radial_spec_reaches_its_source(monkeypatch):
    data = _data(**RADIAL)
    data.dataset_type = "bart_kspace"
    monkeypatch.setattr(build, "route_for", lambda d: "bart_kspace")
    monkeypatch.setattr(build, "plan_for", lambda d: SINGLE)
    monkeypatch.setattr(build, "declares_test_set_in", lambda d: False)
    monkeypatch.setattr(build, "plain", lambda value, where: value)
    section = build.datasets_section(SimpleNamespace(data=data))
    assert "bart_kspace_radial" in repr(section)


def test_the_shell_passes_the_specs_options(monkeypatch):
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane.datasets import bart as shell
    from spectramr.data.precision import active_precision

    passed = []
    index = type(
        "I",
        (),
        {
            "__init__": lambda s, f, e, o: passed.append((f, e, o)),
        },
    )
    monkeypatch.setattr(shell, "native", SimpleNamespace(DatasetIndex=index))
    data = _data(bart_dim_map=DAM, b1_from_dam=True, b1_nominal_flip_deg=45.0)
    shell.BartKspaceDataset(["/nowhere/scan"], data.bart)
    want = bart_split(data, validation=True, precision=active_precision())
    assert passed == [(want[0], [("/nowhere/scan", None, "scan", [], [])], want[1])]


@pytest.mark.parametrize(
    "kw",
    [{"bart_dim_map": DAM, "b1_from_dam": True, "b1_nominal_flip_deg": 45.0}, RADIAL],
)
def test_the_served_options_are_the_familys_declared_ones(kw):
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane_spec.validate import plane_table

    family, options = bart_split(_data(**kw), validation=False, precision=SINGLE)
    row = plane_table()["dataset"][family]
    assert row["status"] == "served" and {n for n, _ in options} == set(row["options"])


def test_the_native_role_table_is_the_schemas_role_order():
    import os
    import re
    from pathlib import Path

    from spectramr.config.schemas.data.bart import BART_ROLE_ORDER

    io = Path(os.environ.get("SPECTRAMR_IO_DIR", Path(__file__).parents[5] / "spectramr_io"))
    src = io / "crates/spectramr_io/src/datasets/bart.rs"
    if not src.is_file():
        pytest.skip("the spectramr_io checkout is not beside this tree")
    body = re.search(r"pub const ROLES: \[&str; \d+\] = \[(.*?)\];", src.read_text(), re.S)
    assert body is not None
    assert tuple(re.findall(r'"(\w+)"', body.group(1))) == BART_ROLE_ORDER


def test_the_role_order_lists_each_declarable_role_once_with_the_spatial_roles_last():
    from spectramr.config.schemas.data.bart import _BART_DIM_ROLES, BART_ROLE_ORDER

    assert len(BART_ROLE_ORDER) == len(set(BART_ROLE_ORDER))
    assert set(BART_ROLE_ORDER) == set(_BART_DIM_ROLES)
    assert BART_ROLE_ORDER[0] == "coil"
    assert BART_ROLE_ORDER[-4:] == ("readout", "phase", "phase2", "spoke")

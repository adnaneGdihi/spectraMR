"""A dataset class is looked up by its name, as a string: ``PLANE.dataset(name)``.

The instantiator names the dataset it builds and no longer imports its owner module to key the
lookup. Observed firing: each creator below reaches ``PLANE.dataset`` with a ``str``; the call sites
are all string literals; a cold import of ``chain_classes`` pulls in no legacy dataset module.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("spectramr_io")

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders import dataset_instantiator as di
from spectramr.data.builders.dataset_routes import BuildSides
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.plane_spec._settings import make_settings

INSTANTIATOR = Path(di.__file__)


class _Stub:
    def __init__(self, *args, **kw) -> None:
        self.kw = kw

    @classmethod
    def refuse_unbuilt(cls, *args, **kw) -> None:
        return None

    def __len__(self) -> int:
        return 0


@pytest.fixture
def looked_up(monkeypatch):
    """The names ``PLANE.dataset`` is asked for; each is resolved for real, then stubbed."""
    names: list = []
    resolve = PLANE.dataset

    def spy(name):
        names.append(name)
        resolve(name)
        return _Stub

    monkeypatch.setitem(PLANE.__dict__, "dataset", spy)
    monkeypatch.setattr(di.DatasetInstantiator, "_seed_plan", SeedPlan(master=0), raising=False)
    return names


def _kspace(tmp_path):
    return di.DatasetInstantiator._create_fastmri_universal(
        make_settings(data__dataset_type="kspace").data, [], [], None, None, True
    )


def _nifti(tmp_path, dataset_type="nifti"):
    data = make_settings(data__dataset_type=dataset_type).data
    return di.DatasetInstantiator._create_nifti_universal(data, [], [], None, None)


def _slab(tmp_path):
    data = make_settings(
        data__dataset_type="nifti_paired",
        data__sampling={"patch_size": [16, 16, 1], "enable_slice_2d": True},
    ).data
    return di.DatasetInstantiator._create_nifti_universal(data, [], [], None, None)


def _contrast_aware(tmp_path, unpaired=False):
    data = make_settings(
        data__dataset_type="contrast_aware_paired",
        data__input_contrast={"name": "T1w", "keywords": ["t1"]},
        data__target_contrast={"name": "T2w", "keywords": ["t2"]},
        data__pairing={"unpaired_training": unpaired},
    ).data
    return di.DatasetInstantiator._create_contrast_aware(data, [], [], None, None)


def _quantitative(tmp_path):
    records = [
        {"subject_id": s, "file_id": s, "input_paths": ["a"], "map_paths": {"t1": "a"}}
        for s in ("s0", "s1", "s2", "s3", "s4")
    ]
    (tmp_path / "q.json").write_text(json.dumps(records))
    data = make_settings(
        data__dataset_type="quantitative",
        data__quantitative={"enabled": True, "target_maps": ["t1"], "input_source": "maps"},
        data__source={"root": str(tmp_path), "index_path": str(tmp_path / "q.json")},
        data__split={"validation_fraction": 0.2},
    ).data
    return di.DatasetInstantiator._create_quantitative_dataset(data, None, None)


_ROUTES = {
    "kspace": (_kspace, {"UniversalMRIDataset"}),
    "nifti": (_nifti, {"UniversalMRIDataset"}),
    "nifti_paired": (lambda t: _nifti(t, "nifti_paired"), {"UniversalMRIDataset"}),
    "nifti_paired+slab": (_slab, {"UniversalMRIDataset", "SliceVolumeDataset"}),
    "contrast_aware_paired": (_contrast_aware, {"ContrastAwarePairedDataset"}),
    "contrast_aware_paired+unpaired": (
        lambda t: _contrast_aware(t, True),
        {"ContrastAwarePairedDataset", "UnpairedDomainDataset"},
    ),
    "quantitative": (_quantitative, {"QuantitativeMapDataset"}),
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_the_creator_resolves_its_plane_dataset_by_string(route, looked_up, tmp_path):
    build, want = _ROUTES[route]
    build(tmp_path)
    assert set(looked_up) == want
    assert all(type(name) is str for name in looked_up)


def test_the_slab_route_asks_for_each_name_once_per_split_it_builds(looked_up, tmp_path):
    _slab(tmp_path)
    assert sorted(looked_up) == ["SliceVolumeDataset", "UniversalMRIDataset"]


def _dataset_calls() -> list[ast.Call]:
    tree = ast.parse(INSTANTIATOR.read_text())
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "dataset"
        and ast.unparse(n.func.value) == "PLANE"
    ]


def test_every_dataset_lookup_in_the_instantiator_names_a_string_literal():
    calls = _dataset_calls()
    assert len(calls) >= 14
    for call in calls:
        assert len(call.args) == 1 and not call.keywords, ast.unparse(call)
        arg = call.args[0]
        assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), (
            f"line {call.lineno}: {ast.unparse(call)} is not keyed by a string literal"
        )


def test_every_name_the_instantiator_asks_for_resolves_under_the_plane():
    for call in _dataset_calls():
        arg = call.args[0]
        assert isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        assert PLANE.dataset(arg.value).__name__ == arg.value

def test_an_unknown_name_is_refused_not_defaulted():
    with pytest.raises(PlaneRefused) as err:
        PLANE.dataset("NoSuchDataset")
    assert (err.value.area, err.value.kind) == ("dataset", "NoSuchDataset")


def test_the_class_keyed_call_is_gone():
    with pytest.raises(TypeError):
        PLANE.dataset(type("M4RawRepetitionDataset", (), {}))  # ty: ignore[invalid-argument-type]  # a class key is the thing under test


def test_the_buildsides_enum_lives_with_the_routes():
    assert BuildSides.of(train_only=True, val_only=False) is BuildSides.TRAIN


_PRODUCTION_BUILDS = """
import sys
{plant}
import spectramr.pipelines.infer
from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from tests.unit.infrastructure.builders.directors.test_build_guard import _build

install_plan(SeedPlan(master=0))
_build(seed=1, split=42)
flow = DataConfigSchema(
    dataset_type="flow_synthetic",
    flow_synthetic={{"enabled": True, "grid": [16, 24, 20], "train_subjects": 1, "val_subjects": 1}},
    phase_contrast={{"enabled": True, "venc": 1.5}},
)
train, _ = DatasetInstantiator.create_datasets(
    flow, [], [], None, None, seed_plan=SeedPlan(master=0)
)
assert type(train).__module__.startswith("spectramr.data.plane"), type(train)
print("torchio" in sys.modules)
"""


@pytest.mark.parametrize(
    ("plant", "expected"), [("", "False"), ("sys.modules['torchio'] = sys", "True")]
)
def test_the_generated_production_routes_never_import_torchio(plant, expected):
    """``spectramr infer``, the director's PDE build and the flow route; the plant shows it can fail."""
    out = subprocess.run(
        [sys.executable, "-c", _PRODUCTION_BUILDS.format(plant=plant)],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == expected

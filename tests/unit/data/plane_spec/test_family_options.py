"""The PDE and M4Raw-triplet derivations: the split the instantiator builds, the family it picks,
the options the plane shells pass, and the spec's dataset items made of the same calls."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.core.seed_streams import STREAM_SPECS
from spectramr.data.index.pde_seed import pde_sample_seed
from spectramr.data.plane.datasets.darcy import make_pde_dataset
from spectramr.data.plane_spec import build
from spectramr.data.plane_spec import family_options as F
from spectramr.data.plane_spec.split_families import RUN_SEEDED, SPLIT_FAMILIES
from spectramr.data.precision import PrecisionPlan, active_precision, precision_options

SINGLE = PrecisionPlan()
#: ``run.seeds`` with no stream overridden: every user-facing override key, unset.
_NO_OVERRIDES = {
    spec.seeds_key or stream.value: None
    for stream, spec in STREAM_SPECS.items()
    if spec.user_facing
}
PRECISION = precision_options(SINGLE)


class _Data(SimpleNamespace):
    model_fields: ClassVar[dict] = {}


def _pde_data(problem=None, n=None, patch=(16, 1, 1)):
    sampling = SimpleNamespace(num_synthetic_samples=n, patch_size=list(patch))
    return _Data(pde_problem=problem, sampling=sampling)


def test_the_pde_split_is_the_instantiators():
    data = _pde_data("darcy_2d", 200, (64, 64, 1))
    assert F.pde_split(data, validation=False, run_seed=7) == {
        "problem": "darcy_2d",
        "n_samples": 200,
        "resolution": 64,
        "run_seed": 7,
        "split": "train",
    }
    assert F.pde_split(data, validation=True, run_seed=7) == {
        "problem": "darcy_2d",
        "n_samples": 20,
        "resolution": 64,
        "run_seed": 7,
        "split": "val",
    }
    default = F.pde_split(_pde_data(), validation=True, run_seed=0)
    assert (default["problem"], default["n_samples"]) == ("burgers_1d", 100)


def test_the_run_seed_option_is_the_plans_split_root():
    from spectramr.core.seeding import SeedPlan

    plan = SeedPlan(master=42, split=3, data_rank=2)
    assert F.pde_run_seed(plan) == plan.split_seed() == 3
    assert F.pde_run_seed(SeedPlan(master=42, split=3, overrides=(("split", 8),))) == 8


def _item_seeds(plan) -> list[int]:
    root = F.pde_run_seed(plan)
    return [
        pde_sample_seed(root, problem, split, i)
        for problem in F.PDE_FAMILIES
        for split in ("train", "val")
        for i in range(3)
    ]


def test_planted_two_master_seeds_with_one_split_seed_draw_the_same_items():
    from spectramr.core.seeding import SeedPlan

    assert _item_seeds(SeedPlan(master=1, split=42)) == _item_seeds(SeedPlan(master=2, split=42))


def test_planted_two_split_seeds_draw_different_items():
    from spectramr.core.seeding import SeedPlan

    a, b = _item_seeds(SeedPlan(master=1, split=42)), _item_seeds(SeedPlan(master=1, split=43))
    assert not set(a) & set(b)


def test_the_stamp_names_the_split_root():
    from spectramr.core.seeding import SeedPlan

    stamp = F.pde_seed_stamp(SeedPlan(master=5, split=11))
    assert (stamp["root"], stamp["root_seed"], stamp["stream"]) == ("split", 11, "data_sample")


def test_an_unknown_problem_is_refused_as_the_owner_refuses_it():
    with pytest.raises(ValueError) as want:
        make_pde_dataset("heat", 1, 8, run_seed=0, split="train")
    with pytest.raises(ValueError) as got:
        F.pde_options("heat", resolution=8, run_seed=0, split="train", precision=SINGLE)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    ("problem", "patch"), [("burgers_1d", (128, 1, 1)), ("darcy_2d", (64, 64, 1))]
)
def test_the_spec_item_is_what_the_plane_shell_passes(problem, patch, monkeypatch):
    pytest.importorskip("spectramr_io")
    import spectramr.data.plane.datasets.burgers as shell
    from spectramr.data.plane.datasets.darcy import make_pde_dataset

    passed = []
    fake = SimpleNamespace(
        DatasetIndex=lambda family, entries, options: passed.append((family, options))
    )
    monkeypatch.setattr(shell, "native", fake)
    data = _pde_data(problem, 30, patch)
    for validation in (False, True):
        split = F.pde_split(data, validation=validation, run_seed=11)
        make_pde_dataset(**split)
        family, options = F.pde_split_options(
            data, validation=validation, precision=active_precision(), run_seed=11
        )
        assert passed.pop() == (family, options)
        assert family == F.PDE_FAMILIES[problem]
        assert (dict(options)["run_seed"], dict(options)["split"]) == (11, split["split"])


def _triplet_data(raw=None, views=False):
    block = SimpleNamespace(raw_repetition_root=raw, contrastive_views=views)
    mc = SimpleNamespace(
        contrast_map={"flair": 7, "T1": 5, "t2": 6}, positive_sampling="co_registered_subject"
    )
    return _Data(m4raw_triplet=block, multi_contrast=mc)


@pytest.mark.parametrize("validation", [False, True])
def test_the_triplet_family_and_options_follow_the_config(validation):
    split = F.m4raw_triplet_split
    contrasts, raw = ("group", "contrasts"), ("group", "repetitions_x_contrasts")
    assert split(_triplet_data(), validation=validation, precision=SINGLE) == (
        "m4raw_group",
        [contrasts, *PRECISION, ("views", "none")],
    )
    views = "fixed" if validation else "drawn"
    assert split(_triplet_data(views=True), validation=validation, precision=SINGLE) == (
        "m4raw_group",
        [contrasts, *PRECISION, ("views", views), ("contrast_ids", [5, 6, 7])],
    )
    pairs = "first" if validation else "drawn"
    assert split(_triplet_data(raw="R"), validation=validation, precision=SINGLE) == (
        "m4raw_group",
        [raw, ("pairs", pairs), *PRECISION],
    )


def test_the_triplet_refusals_are_the_instantiators():
    with pytest.raises(ValueError, match=r"requires a data\.m4raw_triplet block"):
        F.m4raw_triplet_source(SimpleNamespace(m4raw_triplet=None))
    with pytest.raises(ValueError, match="unset raw_repetition_root"):
        F.m4raw_triplet_source(_triplet_data(raw="R", views=True))
    bad = _triplet_data(views=True)
    bad.multi_contrast.positive_sampling = "augmentation"
    with pytest.raises(ValueError, match="positive_sampling 'augmentation'"):
        F.m4raw_triplet_split(bad, validation=False, precision=SINGLE)


@pytest.mark.parametrize(
    ("route", "family"), [("pde_synthetic", "pde_darcy"), ("m4raw_triplet", "m4raw_group")]
)
def test_the_dataset_section_names_the_family_the_config_picks(route, family, monkeypatch):
    data = _pde_data("darcy_2d", 10, (8, 8, 1)) if route == "pde_synthetic" else _triplet_data()
    data.dataset_type = route
    monkeypatch.setattr(build, "route_for", lambda d: route)
    monkeypatch.setattr(build, "plan_for", lambda d: SINGLE)
    monkeypatch.setattr(build, "declares_test_set_in", lambda d: False)
    monkeypatch.setattr(build, "plain", lambda value, where: value)
    run = SimpleNamespace(seed=9, seeds=SimpleNamespace(split=42, strict=False, **_NO_OVERRIDES))
    train, val = build.datasets_section(SimpleNamespace(data=data, run=run))
    assert (train["kind"], val["kind"], train["route"]) == (family, family, route)
    seeded = {"run_seed": 42} if route in RUN_SEEDED else {}
    want = SPLIT_FAMILIES[route](data, validation=True, precision=SINGLE, **seeded)
    assert val["options"] == dict(want[1])
    if route == "pde_synthetic":  # the split root (42), not run.seed (9)
        assert [(o["run_seed"], o["split"]) for o in (train["options"], val["options"])] == [
            (42, "train"),
            (42, "val"),
        ]


def test_the_served_options_are_the_families_declared_ones():
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane_spec.validate import plane_table

    rows = plane_table()["dataset"]
    cases = [
        F.pde_options("burgers_1d", resolution=8, run_seed=0, split="train", precision=SINGLE),
        F.pde_options("darcy_2d", resolution=8, run_seed=0, split="val", precision=SINGLE),
        F.m4raw_triplet_split(_triplet_data(views=True), validation=False, precision=SINGLE),
        F.m4raw_triplet_split(_triplet_data(raw="R"), validation=False, precision=SINGLE),
    ]
    for family, options in cases:
        assert rows[family]["status"] == "served"
        assert {n for n, _ in options} <= set(rows[family]["options"]), family


def _flow_data(**update):
    from spectramr.config.schemas.data import DataConfigSchema

    flow = {"enabled": True, "grid": (8, 8, 8), "frames": 2, "coils": 2}
    data = DataConfigSchema(
        dataset_type="flow_synthetic",
        phase_contrast={"enabled": True, "venc": 1.5},
        flow_synthetic=flow,
    )
    return data.model_copy(update={k: getattr(data, k).model_copy(update=v) for k, v in update.items()})


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"flow_synthetic": {"enabled": False}}, "flow_synthetic.enabled"),
        ({"phase_contrast": {"enabled": False}}, "data.phase_contrast"),
        ({"source": {"index_path": "/x.json"}}, "index_path"),
        ({"augmentation": {"enabled": True}}, "augmentation"),
    ],
)
def test_the_flow_refusals_are_the_specs(update, match):
    data = _flow_data(**update)
    with pytest.raises(ValueError, match=match):
        F.flow_synthetic_split(data, validation=False, precision=SINGLE)


@pytest.mark.parametrize("validation", [False, True])
def test_the_flow_shell_passes_the_specs_options(validation, monkeypatch):
    pytest.importorskip("spectramr_io")
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.plane.datasets import flow_synthetic as shell

    passed = []
    fake = SimpleNamespace(DatasetIndex=lambda family, e, options: passed.append((family, options)))
    monkeypatch.setattr(shell, "native", fake)
    data = _flow_data()
    split = "val" if validation else "train"
    shell.FlowSyntheticDataset(
        data.flow_synthetic, 1.5, "four_point_reference", split, SeedPlan(master=1)
    )
    want = F.flow_synthetic_split(data, validation=validation, precision=SINGLE)
    assert passed == [want] and dict(want[1])["split"] == split


def test_the_oracle_refusal_is_the_instantiators_and_the_shell_passes_the_specs_options(
    monkeypatch,
):
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    off = SimpleNamespace(oracle_bssfp=SimpleNamespace(enabled=False))
    with pytest.raises(ValueError) as owner:
        DatasetInstantiator._create_oracle_bssfp_dataset(off, None, None)
    with pytest.raises(ValueError) as spec:
        F.oracle_bssfp_split(off, validation=False, precision=SINGLE)
    assert str(spec.value) == str(owner.value) and "enabled=true" in str(owner.value)
    on = SimpleNamespace(oracle_bssfp=SimpleNamespace(enabled=True))
    assert F.oracle_bssfp_split(on, validation=True, precision=SINGLE) == (
        "volume",
        [("layout", "bssfp"), *PRECISION],
    )
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane.datasets import _source
    from spectramr.data.plane.datasets import oracle_bssfp as shell

    passed = []
    refuse = staticmethod(lambda family, options: None)
    fake = SimpleNamespace(
        DatasetIndex=type("I", (), {"__init__": lambda s, f, e, o: passed.append((f, o)), "refuse": refuse})
    )
    monkeypatch.setattr(_source, "native", fake)
    shell.OracleBssfpDataset([{"stack": "/x/a.nii", "b0_map": "/x/b0.nii"}])
    assert passed == [("volume", [("layout", "bssfp"), *precision_options(active_precision())])]


def test_the_new_routes_serve_only_declared_options():
    pytest.importorskip("spectramr_io")
    from spectramr.data.plane_spec.validate import plane_table

    rows = plane_table()["dataset"]
    on = SimpleNamespace(oracle_bssfp=SimpleNamespace(enabled=True))
    for family, options in (
        F.oracle_bssfp_split(on, validation=False, precision=SINGLE),
        F.flow_synthetic_split(_flow_data(), validation=True, precision=SINGLE),
    ):
        assert rows[family]["status"] == "served"
        assert {n for n, _ in options} <= set(rows[family]["options"]), family

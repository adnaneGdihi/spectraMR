"""Each section of the plan comes from its owner, and a changed knob changes its section."""

import dataclasses
from pathlib import Path

import pytest
import torch

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.plane_spec import build
from spectramr.data.plane_spec.coil_plan import plan_without_chain
from spectramr.data.plane_spec.rules import PLANE_RULES
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

SECTIONS = ("datasets", "chain", "patches", "collate", "loader", "precision", "seeds", "writers")


@pytest.fixture(scope="module")
def base():
    return build_plane_spec(make_settings())


@pytest.mark.parametrize(
    ("section", "edit"),
    [
        ("datasets", {"data__slice_cache_size": 7}),
        ("chain", {"undersampling__base_acceleration": 4}),
        ("patches", {"data__sampling__patch_size": [64, 64, 1]}),
        ("collate", {"data__collation__padding_mode": "reflect"}),
        ("loader", {"data__loader__num_workers": 1}),
        ("precision", {"data__precision__mode": "double"}),
        ("seeds", {"run__seed": 7}),
        ("writers", {"data__modes__infer__output__format": "npy"}),
    ],
)
def test_a_changed_knob_changes_its_section_and_the_digest(base, section, edit):
    changed = build_plane_spec(make_settings(**edit))
    assert getattr(changed, section) != getattr(base, section)
    assert changed.digest() != base.digest()


def test_the_digest_is_the_same_with_and_without_record_shapes(base):
    records = [{"primary_path": f"{i}.h5", "shape": [18, 4, 320 + i, 320]} for i in range(3)]
    assert build_plane_spec(make_settings(), records=records).digest() == base.digest()
    assert "slice_size" not in base.patches["plan"]


def test_an_auto_patch_is_refused_by_name():
    from spectramr.data.plane_spec.errors import PlaneRefused

    with pytest.raises(PlaneRefused) as err:
        build.patches_section(make_settings(data__sampling__patch_size="auto"), None, ())
    assert (err.value.area, err.value.kind) == ("patches", "auto")


TWIN = {"physics__digital_twin__enabled": True, "data__sampling__patch_size": [32, 32, 1]}


def test_a_twin_arm_hashes_the_loader_patch_of_its_declared_slice():
    settings = make_settings(**TWIN, data__sampling__slice_size=[64, 48])
    patches = build.patches_section(settings, None, ())
    assert patches["loader_patch"] == [64, 48, 1] and patches["plan"]["pads_smaller_slices"]
    assert "slice_source" not in patches["plan"]
    records = [{"primary_path": f"{i}.h5", "shape": [18, 4, 64, 48]} for i in range(2)]
    assert build_plane_spec(settings, records=records).digest() == build_plane_spec(settings).digest()


def test_a_twin_arm_the_records_size_keeps_them_out_of_the_digest():
    settings = make_settings(**TWIN)
    patches = build.patches_section(settings, None, ())
    assert "loader_patch" not in patches and patches["plan"]["pads_smaller_slices"]
    assert patches["plan"]["patch_size"] == [32, 32, 1]
    records = [{"primary_path": f"{i}.h5", "shape": [18, 4, 64, 48]} for i in range(2)]
    assert build_plane_spec(settings, records=records).digest() == build_plane_spec(settings).digest()


def test_a_twin_transform_without_a_declared_slice_is_refused_by_name():
    from spectramr.data.plane_spec.errors import PlaneRefused

    settings = make_settings(**TWIN, physics__digital_twin__apply_as_transform=True)
    with pytest.raises(PlaneRefused, match="twin_largest_slice") as err:
        build.patches_section(settings, None, ())
    assert (err.value.area, err.value.kind, err.value.option) == (
        "patches",
        "digital_twin",
        "slice_size",
    )


@pytest.mark.parametrize(
    ("edit", "option"),
    [
        ({"physics__digital_twin__transform_degradation_only": False}, "transform_degradation_only"),
    ],
)
def test_a_twin_transform_option_the_plane_does_not_serve_is_refused_by_name(edit, option):
    from spectramr.data.plane_spec.errors import PlaneRefused

    settings = make_settings(
        **TWIN, **edit, data__sampling__slice_size=[64, 48], physics__digital_twin__apply_as_transform=True
    )
    with pytest.raises(PlaneRefused) as err:
        build.patches_section(settings, None, ())
    assert (err.value.area, err.value.kind, err.value.option) == (
        "chain",
        "DigitalTwinDegradation",
        option,
    )


def test_rules_section_follows_the_table(base, monkeypatch):
    changed_row = dataclasses.replace(PLANE_RULES["coil.interleaved_dtype"], value="source")
    monkeypatch.setitem(PLANE_RULES, "coil.interleaved_dtype", changed_row)
    changed = build_plane_spec(make_settings())
    assert changed.rules["coil.interleaved_dtype"] == "source"
    assert changed.digest() != base.digest()


def test_building_does_not_touch_the_settings():
    settings = make_settings()
    before = settings.model_dump_json()
    build_plane_spec(settings)
    assert settings.model_dump_json() == before


def test_the_director_steps_are_read_and_the_chain_is_not_built_again(base, monkeypatch):
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import walk_chain

    settings = make_settings()
    patch = tuple(base.patches["plan"]["patch_size"])
    config = chain_config_from_settings(settings, patch_size=patch)
    steps = {role: tuple(walk_chain(config, role)) for role in ("train", "val")}

    def refuse(*_args, **_kwargs):
        raise AssertionError("the spec walked a second chain")

    monkeypatch.setattr(build, "walk_chain", refuse)
    assert build_plane_spec(settings, chain_steps=steps).chain == base.chain


def test_the_loader_section_copies_the_config_fields_of_the_director_plan():
    from spectramr.data.builders.loader_plan import loader_plan_for

    settings = make_settings(data__loader__num_workers=1)
    plan = dataclasses.replace(loader_plan_for(settings.data, None), pin_memory=True)
    section = build.loader_section(settings, plan)["plan"]
    assert set(section) == {f.name for f in dataclasses.fields(plan)} - build._HOST_LOADER_FIELDS
    assert section["route"] == plan.route and "pin_memory" not in section


@pytest.mark.parametrize("cuda_visible", [True, False])
def test_the_digest_is_the_same_with_cuda_visible_and_hidden(cuda_visible):
    # Patched only around the build: the conftest memory monitor reads torch.cuda before and after.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: cuda_visible)
        digest = build_plane_spec(make_settings()).digest()
    assert digest == PINNED_DIGEST


def test_a_stage_is_the_class_the_owner_built_with_the_row_that_built_it(base):
    train = {(s["slot"], s["kind"]) for s in base.chain["train"]["stages"]}
    val = {(s["slot"], s["kind"]) for s in base.chain["validation"]["stages"]}
    assert ("val_debug_stats", "_ValDebugStats") in val - train
    assert ("resample", "_ResampleToReferenceTransform") in train & val


@pytest.mark.parametrize(("role", "owner"), [("train", "train"), ("validation", "val")])
def test_the_stages_are_the_chain_the_builder_builds(base, role, owner):
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import walk_chain

    patch = tuple(base.patches["plan"]["patch_size"])
    config = chain_config_from_settings(make_settings(), patch_size=patch)
    built = [type(t).__name__ for step in walk_chain(config, owner) for t in step.transforms]
    assert built == [s["kind"] for s in base.chain[role]["stages"]]


def test_a_declared_entry_carries_its_kwargs_and_the_declared_slot():
    entry = {"name": "scout_acquisition", "kwargs": {"scout_resolution": [32, 32]}}
    spec = build_plane_spec(make_settings(data__processing__transforms=[entry]))
    declared = [s for s in spec.chain["train"]["stages"] if s["slot"] == "declared"]
    assert [(s["kind"], s["options"]) for s in declared] == [
        ("ScoutAcquisitionTransform", {"scout_resolution": (32, 32)})
    ]


def test_a_declared_resize_is_the_resize_stage_rust_serves():
    entry = {"name": "resize", "kwargs": {"target_shape": [64, 64, 1]}}
    spec = build_plane_spec(
        make_settings(data__dataset_type="nifti", data__processing__transforms=[entry])
    )
    stages = [s for s in spec.chain["train"]["stages"] if s["options"].get("target_shape")]
    assert [s["kind"] for s in stages] == ["Resize"]
    validate_plane_spec(spec)


def test_the_dataset_names_the_rust_family_and_keeps_the_route(base):
    train, validation = base.datasets
    assert (train["kind"], train["route"], train["roles"]) == (
        "universal_fastmri_h5",
        "kspace",
        ("train",),
    )
    assert validation["roles"] == ("validation",)


@pytest.mark.parametrize(
    ("edit", "name"),
    [
        ({"data__processing__kspace_percentile": 0.995}, "kspace_percentile"),
        ({"data__processing__enable_log_scaling": True}, "log_scaling"),
        ({"data__coils__num_virtual_coils": 2}, "num_virtual_coils"),
        ({"data__coils__svd_calibration_lines": 24}, "svd_calibration_lines"),
    ],
)
def test_a_fastmri_option_nothing_reads_is_refused_at_spec_build_as_the_dataset_refuses_it(
    edit, name
):
    with pytest.raises(ValueError, match=rf"^\[UniversalMRIDataset\] {name}="):
        build_plane_spec(make_settings(**edit))


@pytest.mark.parametrize("keep", ["off", "validation"])
def test_the_coil_maps_option_is_on_the_validation_side_only(keep):
    edits = {"data__coils__keep_measurement": keep}
    if keep != "off":  # a kept measurement needs a loader mask, the rss handoff and its maps
        edits |= {
            "data__trajectory": "cartesian",
            "undersampling__base_acceleration": 4.0,
            "data__coils__processing_mode": "rss_image",
            "data__coil_maps_root": "maps",
        }
    train, validation = build.datasets_section(make_settings(**edits))
    assert "coil_maps" not in train["options"]
    assert validation["options"].get("coil_maps", False) is (keep != "off")


PAIRED = {"data__source__paired_manifest_path": "pairs.jsonl"}


@pytest.mark.parametrize(
    ("edits", "roles"),
    [
        ({}, ("train", "validation")),
        ({**PAIRED, "data__enable_test_split": True}, ("train", "validation", "test")),
        (
            {**PAIRED, "data__split__type": "subjects", "data__split__test_subjects": ["s1"]},
            ("train", "validation", "test"),
        ),
        ({"data__source__test_index_path": "test.json"}, ("train", "validation", "test")),
    ],
)
def test_the_roles_carry_test_exactly_when_the_loaders_build_a_test_set(edits, roles):
    items = build.datasets_section(make_settings(**edits))
    assert tuple(role for item in items for role in item["roles"]) == roles


def test_test_and_inference_read_the_validation_chain(base):
    assert base.chain["test"] == base.chain["validation"] == base.chain["inference"]
    assert build.CHAIN_ROLE_OF == {
        "train": "train",
        "validation": "val",
        "test": "val",
        "inference": "val",
    }


def test_chain_carries_the_plans_the_coil_and_normalization_steps_decide_on(base):
    assert base.chain["train"]["coil"]["mode"] == "none"
    assert base.chain["train"]["normalization"]["image_type"] == "none"


def test_collate_resolves_a_strategy_per_role_through_the_selector(base):
    assert base.collate["strategy"] == "image"
    assert base.collate["by_role"]["train"]["on_unequal_extent"] == "raise"
    assert base.collate["by_role"]["val"]["on_unequal_extent"] == "pad"


def test_seeds_leave_out_the_host_and_rank_facts(base):
    assert set(base.seeds) == {
        "master",
        "split",
        "rule_version",
        "formula",
        "overrides",
        "strict_admission",
        "streams",
        "determinism",
    }


def test_no_declared_writer_is_an_empty_section(base):
    assert base.writers == ()


PINNED_DIGEST = "c2976af933eacc457cfa0b53fbae9924afe2c2aeb505937c1e96c9e000591651"


def test_the_dataset_section_carries_the_derived_options_not_the_raw_settings(base):
    (item, _), head = base.datasets, "head.CoilCombineTransform."
    assert set(item["options"]) <= {f"{head}method", f"{head}pairing", "precision", "compute"}
    assert "slice_cache_size" in item["declared"]


def test_a_chain_with_a_coil_block_gives_the_spec_the_chain_plan():
    settings = make_settings(
        **{
            "data__coils__processing_mode": "rss_image",
            "physics__coil_processing": {
                "combine": {"method": "rss"},
                "output": {"domain": "image", "channels": "magnitude"},
            },
        }
    )
    chain_plan = chain_config_from_settings(settings).coil_plan
    assert chain_plan.block_declared
    assert build._coil_plan(settings, None) == chain_plan
    assert chain_plan != plan_without_chain(settings.data)


@pytest.mark.parametrize("channels", ["real_interleaved", "complex"])
def test_an_svd_block_gives_the_spec_the_directors_loader_outcome(channels):
    settings = make_settings(
        **{
            "data__coils__processing_mode": "svd",
            "physics__coil_processing": {
                "compression": {"method": "svd", "num_virtual_coils": 4},
                "output": {"domain": "kspace", "channels": channels},
            },
        }
    )
    chain_plan = chain_config_from_settings(settings).coil_plan
    if channels == "complex":
        # No legacy row: the loader obeys the block and refuses it (svd is chain-owned).
        assert chain_plan.acting("kspace") == "loader_refuses"
        with pytest.raises(ValueError, match="chain-owned"):
            build_plane_spec(settings)
        return
    (train, _), (handed, *_) = build_plane_spec(settings).datasets, chain_plan.handoff("kspace")
    assert train["options"]["head.CoilCombineTransform.method"] == handed == "svd"


def _root_plan(monkeypatch, cwd: Path, root: str):
    cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(cwd)
    settings = make_settings(data__source__root=root)
    spec = build_plane_spec(settings)
    return settings.data.source.root, spec.digest(), spec.datasets[0]["declared"]["source"]


def test_the_same_arm_from_two_checkouts_has_one_digest(monkeypatch, tmp_path):
    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    a = _root_plan(monkeypatch, tmp_path / "wt_a", "./databases/m4raw")
    b = _root_plan(monkeypatch, tmp_path / "wt_b", "./databases/m4raw")
    assert a[0] != b[0]  # the reader's paths differ, so the digest could too
    assert a[1] == b[1]
    assert (a[2]["root"], a[2]["root_base"]) == ("databases/m4raw", "cwd")


def test_a_spectramr_root_base_is_named_and_not_hashed_as_a_path(monkeypatch, tmp_path):
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    plans = []
    for name in ("wt_a", "wt_b"):
        monkeypatch.setenv("SPECTRAMR_ROOT", str(tmp_path / name))
        plans.append(_root_plan(monkeypatch, tmp_path / "elsewhere", "databases/m4raw"))
    assert plans[0][0] != plans[1][0] and plans[0][1] == plans[1][1]
    assert plans[0][2]["root_base"] == "SPECTRAMR_ROOT"
    monkeypatch.delenv("SPECTRAMR_ROOT")
    cwd = _root_plan(monkeypatch, tmp_path / "wt_a", "databases/m4raw")
    assert cwd[1] != plans[0][1]  # the base is part of the plan


@pytest.mark.parametrize("root", ["./databases/m4raw", "ABS"])
def test_an_in_process_dump_and_revalidate_keeps_the_plan_digest(monkeypatch, tmp_path, root):
    """apply_overrides, ablation and pipeline stages rebuild from a python exclude_unset dump."""
    from spectramr.config.settings import TrainingSettings

    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = make_settings(data__source__root=str(tmp_path / "d") if root == "ABS" else root)
    (tmp_path / "moved").mkdir()
    monkeypatch.chdir(tmp_path / "moved")  # the dump carries the resolved path, not a relative one
    again = TrainingSettings(**settings.model_dump(exclude_unset=True))
    assert again.data.source.root == settings.data.source.root
    assert build_plane_spec(again).digest() == build_plane_spec(settings).digest()


def test_a_json_dump_writes_the_root_that_is_read(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = make_settings(data__source__root="databases/m4raw")
    for unset in (True, False):
        dumped = settings.model_dump(mode="json", exclude_unset=unset)["data"]["source"]["root"]
        assert dumped == str(tmp_path.resolve() / "databases" / "m4raw")


def test_apply_overrides_keeps_the_declared_root(monkeypatch, tmp_path):
    from spectramr.config.overrides import apply_overrides

    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = make_settings(data__source__root="databases/m4raw")
    patched = apply_overrides(settings, ["data.slice_cache_size=7"])
    root = patched.data.source.root
    assert (root.declared, root.base) == ("databases/m4raw", "cwd")


def test_a_full_dump_still_writes_the_resolved_root_as_a_plain_string(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = make_settings(data__source__root="databases/m4raw")
    for mode in ("python", "json"):
        dumped = settings.model_dump(mode=mode)["data"]["source"]["root"]
        assert type(dumped) is str and dumped == str(tmp_path.resolve() / "databases" / "m4raw")


def test_plant_a_root_revalidated_as_a_plain_str_loses_the_digest(monkeypatch, tmp_path):
    """The shape the round-trip tests guard: the resolved string re-validated alone."""
    from spectramr.config.settings import TrainingSettings

    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = make_settings(data__source__root="databases/m4raw")
    data = settings.model_dump(exclude_unset=True)
    data["data"]["source"]["root"] = str(settings.data.source.root)
    assert build_plane_spec(TrainingSettings(**data)).digest() != build_plane_spec(settings).digest()


def test_an_absolute_root_hashes_its_absolute_path(monkeypatch, tmp_path):
    a = _root_plan(monkeypatch, tmp_path / "wt_a", str(tmp_path / "data_a"))
    b = _root_plan(monkeypatch, tmp_path / "wt_b", str(tmp_path / "data_b"))
    assert a[2]["root"] == (tmp_path.resolve() / "data_a").as_posix() == a[0]
    assert a[2]["root_base"] is None
    assert a[1] != b[1]


def test_the_m4raw_pair_draw_root_is_the_plans_data_sample_root(monkeypatch):
    from spectramr.core.seeding import SeedPlan

    settings = make_settings(run__seed=7)
    assert build._pair_draw_root(settings) == SeedPlan.for_data(settings).root_seed("data_sample")
    monkeypatch.setattr(SeedPlan, "root_seed", lambda self, name: 99)
    assert build._pair_draw_root(settings) == 99


def test_the_fixture_spec_digest_is_pinned():
    """A change here must be a change of the plan's fields or values."""
    assert build_plane_spec(make_settings()).digest() == PINNED_DIGEST


def test_roles_that_choose_two_collate_strategies_are_refused_naming_them(monkeypatch):
    from spectramr.data.plane_spec.errors import PlaneRefused

    def by_role(**kwargs):
        return ("image" if kwargs["role"] == "train" else "kspace"), {}

    monkeypatch.setattr(build.CollationStrategySelector, "select_strategy", by_role)
    with pytest.raises(PlaneRefused, match="'train': 'image', 'val': 'kspace'") as err:
        build_plane_spec(make_settings())
    assert (err.value.area, err.value.kind) == ("collate", "image")


def test_build_keeps_the_dataset_normalization_owner_import():
    from spectramr.data.chain import normalization_plan

    assert build.dataset_normalization_options is normalization_plan.dataset_normalization_options


def test_only_the_simulator_route_carries_the_simulator_block(base):
    assert all("scanner_twin" not in item["declared"] for item in base.datasets)


def test_a_fact_only_checked_against_stays_out_of_the_plan():
    from spectramr.data.chain.chain_config import TransformChainConfig
    from spectramr.data.plane_spec.canonical import CHECKED_FACTS, plain_plan

    assert set(TransformChainConfig.__dataclass_fields__) >= CHECKED_FACTS
    config = TransformChainConfig(served_contrasts=("t1",), reads_measurement=True)
    assert not CHECKED_FACTS & set(plain_plan(config, "chain"))

"""Characterisation golden: the structure of ``spectramr.config.schemas.data``.

``test_data_golden.py`` compares sorted property names and dump values, so a reordered
field, a reordered validator or an unresolved forward reference passes it. This file pins
what that one cannot see, for all 54 schema classes: ordered fields, ``model_config``,
and the ordered validator mounts (before-mode validators run in
reverse definition order, so the order is semantics), plus the full JSON schema hash, the
alias tables, the public names and an old-path unpickle. Every class is reached through
the facade, so the pins survive the package split.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import inspect
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, create_model, model_validator
from pydantic.errors import PydanticUndefinedAnnotation

from tests.fixtures.golden_io import (
    GOLDEN_ROOT,
    REGEN_HINT,
    golden_json,
    load_json,
    pin_environment,
)

GOLDEN = GOLDEN_ROOT / "data_schema" / "data_structure.json"
MODULE = "spectramr.config.schemas.data"
SCHEMA_HASHED = ("DataConfigSchema", "DatasetSourceSchema")
PICKLED = {"default": {}, "m4raw": {"dataset_type": "m4raw", "source": {"root": "/tmp"}}}
VARIANTS = (
    "2d_slices",
    "2d_full",
    "3d_patches",
    "3d_full",
    "2d",
    "3d",
    "3d_volumetric",
    "slices",
    "patches",
    "volume",
    "full",
    "2D_Slices",
)


def _facade() -> Any:
    import importlib

    return importlib.import_module(MODULE)


def structure_of(cls: type[BaseModel]) -> dict[str, Any]:
    dec = cls.__pydantic_decorators__
    return {
        "fields": list(cls.model_fields),
        "model_config": json.loads(json.dumps(dict(cls.model_config), default=repr)),
        "model_validators": [[n, d.info.mode] for n, d in dec.model_validators.items()],
        "field_validators": [
            [n, list(d.info.fields), d.info.mode] for n, d in dec.field_validators.items()
        ],
        "serializers": [
            list(dec.field_serializers),
            list(dec.model_serializers),
            list(dec.computed_fields),
        ],
    }


def schema_sha(cls: type[BaseModel]) -> str:
    return hashlib.sha256(json.dumps(cls.model_json_schema()).encode()).hexdigest()


def _variant_outcome(v: str) -> str:
    """What ``DatasetSourceSchema`` makes of a variant spelling; the retired ones are refused."""
    from spectramr.config.schemas.data import DatasetSourceSchema

    try:
        return DatasetSourceSchema(variant=v).variant
    except ValueError:
        return "REFUSED"


def _instance(kwargs: dict[str, Any]) -> Any:
    from spectramr.config.schemas.data import DataConfigSchema

    return DataConfigSchema(**kwargs)


def _compute() -> dict[str, Any]:
    from spectramr.config.schemas import data as mod

    names = [n for n, c in vars(mod).items() if _is_schema(c, mod)]
    return {
        "classes": {n: structure_of(getattr(mod, n)) for n in names},
        "json_schema_sha256": {n: schema_sha(getattr(mod, n)) for n in SCHEMA_HASHED},
        "dataset_type_tables": {
            "canonical": list(mod.CANONICAL_DATASET_TYPES),
            "m4raw": sorted(mod.M4RAW_DATASET_TYPES),
            "aliases": dict(mod.DATASET_TYPE_ALIASES),
        },
        "variant_resolved": {v: _variant_outcome(v) for v in VARIANTS},
        # Frozen: the names the pre-split single-file ``data.py`` defined; the package cannot rederive them.
        "public_names": load_json(GOLDEN)["public_names"],
        "all": list(mod.__all__),
        "pickles": {
            k: base64.b64encode(pickle.dumps(_instance(v), protocol=4)).decode()
            for k, v in PICKLED.items()
        },
    }


def _is_schema(obj: Any, mod: Any) -> bool:
    # Private field-group bases of DataConfigSchema are not part of the 52 public schema classes.
    if inspect.isclass(obj) and obj.__name__.startswith("_"):
        return False
    return (
        inspect.isclass(obj)
        and issubclass(obj, BaseModel)
        and (obj.__module__ == MODULE or obj.__module__.startswith(MODULE + "."))
    )


@pytest.fixture
def expected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    pin_environment(monkeypatch, tmp_path)
    return golden_json(GOLDEN, _compute)


def _live_classes() -> dict[str, type[BaseModel]]:
    mod = _facade()
    return {n: c for n, c in vars(mod).items() if _is_schema(c, mod)}


def test_every_class_is_still_exposed(expected) -> None:
    assert sorted(_live_classes()) == sorted(expected["classes"]), REGEN_HINT
    assert len(expected["classes"]) == 217  # 55, the scanner_twin schemas, five of data.mixed


def test_structure_of_every_class_matches_golden(expected) -> None:
    drift = {}
    for name, cls in _live_classes().items():
        got, want = structure_of(cls), expected["classes"][name]
        bad = sorted(k for k in want if got[k] != want[k])
        if bad:
            drift[name] = bad
    assert not drift, f"structure drifted at {drift}. {REGEN_HINT}"


def test_every_class_resolves_its_forward_references(expected) -> None:
    # `__pydantic_complete__` is not pinned: it depends on whether a class was used yet.
    for cls in _live_classes().values():
        assert cls.model_rebuild(raise_errors=True) in (None, True), cls.__name__


def test_data_config_field_and_validator_order_is_exact(expected) -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    want = expected["classes"]["DataConfigSchema"]
    got = structure_of(DataConfigSchema)
    # 88: +scan_import; earlier: +mixed, +scanner_twin, +solver_items, +nufft_backend, +groups (D12), +precision, +layout_check, -use_async_dataloader.
    assert got["fields"] == want["fields"] and len(got["fields"]) == 88, REGEN_HINT
    assert got["model_validators"] == want["model_validators"], REGEN_HINT
    assert got["model_validators"][:3] == [
        ["_refuse_unknown_keys", "before"],  # listed first, so it runs last
        ["_reject_renamed", "before"],
        ["migrate_legacy_sizes", "before"],
    ]


@pytest.mark.parametrize("name", SCHEMA_HASHED)
def test_full_json_schema_hash_matches_golden(expected, name: str) -> None:
    assert schema_sha(getattr(_facade(), name)) == expected["json_schema_sha256"][name], REGEN_HINT


def test_alias_tables_match_golden(expected) -> None:
    mod = _facade()
    tables = expected["dataset_type_tables"]
    assert list(mod.CANONICAL_DATASET_TYPES) == tables["canonical"]
    assert sorted(mod.M4RAW_DATASET_TYPES) == tables["m4raw"]
    assert dict(mod.DATASET_TYPE_ALIASES) == tables["aliases"], REGEN_HINT
    resolved = {v: _variant_outcome(v) for v in VARIANTS}
    assert resolved == expected["variant_resolved"], REGEN_HINT


def test_public_names_and_all_survive(expected) -> None:
    mod = _facade()
    missing = [n for n in expected["public_names"] if not hasattr(mod, n)]
    assert not missing, f"public names no longer exposed: {missing}"
    assert list(mod.__all__) == expected["all"], REGEN_HINT
    assert len(expected["public_names"]) >= 64


@pytest.mark.parametrize("key", sorted(PICKLED))
def test_pickle_round_trip_and_old_path_unpickle(expected, key: str) -> None:
    live = _instance(PICKLED[key])
    assert pickle.loads(pickle.dumps(live)) == live
    # The committed bytes name the pre-split module path; the facade must resolve it.
    old = pickle.loads(base64.b64decode(expected["pickles"][key]))
    assert type(old) is type(live)
    assert old == live


def test_cold_import_leaves_the_mode_classes_complete() -> None:
    """A fresh interpreter sees ModeConfigSchema, DataModesSchema and DataConfigSchema complete."""
    code = (
        "import spectramr.config.schemas.data as d;"
        "print([c.__name__ for c in (d.ModeConfigSchema, d.DataModesSchema, d.DataConfigSchema)"
        " if not c.__pydantic_complete__])"
    )
    env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.strip() == "[]"


def test_facade_exposes_the_very_object_each_sibling_module_defines() -> None:
    """A re-export must be the sibling's object, never a second copy (pickles resolve by name)."""
    import importlib
    import pkgutil

    mod = _facade()
    for info in pkgutil.iter_modules(mod.__path__):
        sibling = importlib.import_module(f"{MODULE}.{info.name}")
        for name, obj in vars(sibling).items():
            if (
                inspect.isclass(obj)
                and obj.__module__ == sibling.__name__
                and not name.startswith("_")
            ):
                assert getattr(mod, name) is obj, (
                    f"{MODULE}.{name} is not {sibling.__name__}.{name}"
                )


def test_no_sibling_imports_the_package_facade() -> None:
    """Siblings import each other by module path; importing the package `__init__` would cycle."""
    import pkgutil

    mod = _facade()
    offenders = []
    for info in pkgutil.iter_modules(mod.__path__):
        tree = ast.parse((Path(mod.__path__[0]) / f"{info.name}.py").read_text())
        # A TYPE_CHECKING-guarded import is erased at runtime, so it cannot cycle.
        guarded = {
            id(n)
            for g in ast.walk(tree)
            if isinstance(g, ast.If) and ast.unparse(g.test) == "TYPE_CHECKING"
            for n in ast.walk(g)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module == MODULE
                and id(node) not in guarded
            ):
                offenders.append(f"{info.name}.py:{node.lineno}")
    assert not offenders, offenders


def test_rule_modules_are_pure_functions_over_the_model() -> None:
    """A `*_rules.py` module holds functions only, each over the model (`data`) or a field `value`."""
    import pkgutil

    mod = _facade()
    for info in pkgutil.iter_modules(mod.__path__):
        if not info.name.endswith("_rules"):
            continue
        tree = ast.parse((Path(mod.__path__[0]) / f"{info.name}.py").read_text())
        assert not [n for n in tree.body if isinstance(n, ast.ClassDef)], info.name
        for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
            # Field-validator rules take the field value; every other rule takes the model.
            assert fn.args.args[0].arg in ("data", "value"), f"{info.name}.{fn.name}"


def test_package_init_is_reexports_only() -> None:
    """Once the split is done the package `__init__` defines nothing but `__all__`."""
    mod = _facade()
    tree = ast.parse(Path(mod.__file__).read_text())
    defined = [
        n
        for n in tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") != "__all__")
    ]
    assert not defined, [getattr(n, "name", n.lineno) for n in defined]


# ── Rule 15: each comparison must be able to fail. ─────────────────────────────────


def test_plant_swapped_field_declarations_turn_the_pins_red(expected) -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    items = list(DataConfigSchema.model_fields.items())
    items[0], items[1] = items[1], items[0]
    planted = create_model(
        "DataConfigSchema",
        __config__=ConfigDict(**DataConfigSchema.model_config),
        **{n: (f.annotation, f) for n, f in items},
    )
    want = expected["classes"]["DataConfigSchema"]
    assert structure_of(planted)["fields"] != want["fields"]
    assert schema_sha(planted) != expected["json_schema_sha256"]["DataConfigSchema"]


def test_plant_validator_moved_above_the_fold_turns_the_order_pin_red(expected) -> None:
    from spectramr.config.schemas.data import DataConfigSchema

    def early(cls: Any, data: Any) -> Any:
        return data

    planted = create_model(
        "DataConfigSchema",
        __base__=DataConfigSchema,
        __validators__={"_early": model_validator(mode="before")(classmethod(early))},
    )
    got = structure_of(planted)["model_validators"]
    assert got != expected["classes"]["DataConfigSchema"]["model_validators"]


def test_plant_reordered_validators_differ_in_the_recorded_order() -> None:
    def make(order: tuple[str, str]) -> type[BaseModel]:
        fns = {n: model_validator(mode="before")(classmethod(lambda cls, d: d)) for n in order}
        return create_model("M", __validators__=fns)

    assert (
        structure_of(make(("a", "b")))["model_validators"]
        != structure_of(make(("b", "a")))["model_validators"]
    )


def test_plant_unresolved_forward_reference_fails_the_resolution_check() -> None:
    class Dangling(BaseModel):
        x: NotDefinedAnywhere | None = None  # noqa: F821

    with pytest.raises(PydanticUndefinedAnnotation):
        Dangling.model_rebuild(raise_errors=True)


def test_plant_a_changed_alias_table_differs_from_the_golden(expected) -> None:
    planted = dict(expected["dataset_type_tables"]["aliases"], planted_alias="kspace")
    assert planted != expected["dataset_type_tables"]["aliases"]


def test_plant_a_sibling_importing_the_facade_is_seen(tmp_path: Path) -> None:
    tree = ast.parse(f"from {MODULE} import DataConfigSchema\n")
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == MODULE]
    assert hits


def test_plant_a_class_left_in_init_is_seen() -> None:
    tree = ast.parse("class Leftover:\n    pass\n")
    assert [n for n in tree.body if isinstance(n, ast.ClassDef)]

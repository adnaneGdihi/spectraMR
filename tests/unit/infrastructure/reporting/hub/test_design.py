"""The arm diff shows design factors, not output paths, free text or code-version drift."""

from __future__ import annotations

from pathlib import Path

from spectramr.infrastructure.reporting.hub.design import (
    arm_diff,
    by_interest,
    designs,
    flatten,
    reference,
)
from spectramr.infrastructure.reporting.hub.harvest import harvest


def test_flatten_dots_keys_and_serialises_lists() -> None:
    flat = flatten({"a": {"b": 1, "c": [1, 2], "d": {}}})
    assert flat == {"a.b": 1, "a.c": "[1,2]", "a.d": "{}"}


def test_arm_diff_keeps_factors_only() -> None:
    configs = {
        "r1": ("arm_a", {"lr": 1, "out": "/x/arm_a", "metadata": {"name": "a"}, "old": 1}),
        "r2": ("arm_b", {"lr": 2, "out": "/x/arm_b", "metadata": {"name": "b"}}),
    }
    varied, values, drift = arm_diff(configs)
    # "out" differs only by the arm's own name; "metadata" is free text; "old" is drift.
    assert varied == ["lr"]
    assert values == {"r1": {"lr": 1}, "r2": {"lr": 2}}
    assert drift == 1


def test_one_arm_has_no_diff() -> None:
    assert arm_diff({"r1": ("a", {"lr": 1})}) == ([], {"r1": {}}, 0)


def test_designs_read_state_roles_and_arm_text(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    index = harvest(campaigns, out, lambda *_: None)
    camp = designs(campaigns, index["runs"], out)["camp_a"]
    assert camp["description"] == "R sweep"
    assert camp["baselines"] == ["arm_r4"]
    assert camp["roles"]["arm_r8"] == "variant"
    assert "data.processing.transforms" in camp["varied"]
    assert "training.output_dir" not in camp["varied"]
    assert camp["text"]["arm_r4"] == {"description": "arm_r4 arm", "hypothesis": "it helps"}


def test_each_arm_is_read_against_its_own_cell() -> None:
    values = {
        "bound_r4": {"R": 4, "loss": "sup"},
        "bound_r8": {"R": 8, "loss": "sup"},
        "ei_r8": {"R": 8, "loss": "ei"},
    }
    ref = reference(values, ["bound_r4", "bound_r8"])
    assert ref == {"bound_r4": "bound_r4", "bound_r8": "bound_r8", "ei_r8": "bound_r8"}
    assert reference(values, []) == {}


def test_acquisition_cell_outranks_setting_count() -> None:
    # The transform string differs between methods at every R, so only the cell can decide.
    values = {
        "bound_r4": {"t": "sup-r4"},
        "bound_r16": {"t": "sup-r16"},
        "ei_r16": {"t": "ei-r16"},
    }
    cells = {"bound_r4": (4, "poisson"), "bound_r16": (16, "poisson"), "ei_r16": (16, "poisson")}
    assert reference(values, ["bound_r4", "bound_r16"], cells)["ei_r16"] == "bound_r16"


def test_a_baseline_is_its_own_reference() -> None:
    # Two baselines with equal settings: the second one is not an arm of the first.
    values = {"b1": {"lr": 1}, "b2": {"lr": 1}, "arm": {"lr": 2}}
    assert reference(values, ["b1", "b2"]) == {"b1": "b1", "b2": "b2", "arm": "b1"}


def test_shown_settings_say_what_an_arm_changes(campaigns: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    camp = designs(campaigns, harvest(campaigns, out, lambda *_: None)["runs"], out)["camp_a"]
    key = "data.processing.transforms"
    assert camp["shown"]["arm_r4"][key] == "mask"
    assert camp["shown"]["arm_r8"][key] == "mask: acceleration 4 → 8, pattern equispaced → not set"
    assert camp["setting_labels"][key] == "transforms"
    assert camp["short"]["arm_r8"] == "r8"


def test_a_kwarg_only_some_arms_write_is_a_factor() -> None:
    # ``attention_type`` is the factor of an attention study, and the control does not set it.
    configs = {
        "none": ("none", {"model": {"model_kwargs": {"width": 8}}, "old": 1}),
        "self": ("self", {"model": {"model_kwargs": {"width": 8, "attention_type": "self"}}}),
    }
    varied, values, drift = arm_diff(configs)
    assert varied == ["model.model_kwargs.attention_type"]
    assert values["none"] == {"model.model_kwargs.attention_type": None}
    assert drift == 1


def test_settings_read_model_first_then_most_varied() -> None:
    values = {
        "a": {"checkpoint.every": 1, "model.dc": 1, "model.attention": 1, "data.batch": 1},
        "b": {"checkpoint.every": 2, "model.dc": 1, "model.attention": 2, "data.batch": 2},
        "c": {"checkpoint.every": 3, "model.dc": 2, "model.attention": 3, "data.batch": 3},
    }
    assert by_interest(sorted(values["a"]), values) == [
        "model.attention",
        "model.dc",
        "data.batch",
        "checkpoint.every",
    ]

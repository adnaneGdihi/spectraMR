"""Wrong analyses are refused from the declaration alone, before a file is opened."""

import copy

import pytest

from spectramr.config.schemas.analysis import AnalysisConfig
from spectramr.infrastructure.analysis.plan import (
    AnalysisConfigError,
    load_plan,
    plan_analysis,
)

GOOD = {
    "output": "out",
    "inputs": {
        "bold": {"kind": "series", "path": "bold.nii.gz"},
        "events": {"kind": "table", "path": "events.tsv"},
        "maps": {"kind": "volume", "paths": ["a.nii.gz", "b.nii.gz"]},
    },
    "steps": [
        {"name": "smooth", "reads": {"image": "bold"}, "options": {"fwhm_mm": 6}},
        {
            "name": "first_level",
            "id": "model",
            "reads": {"series": "smooth.image", "events": "events"},
            "options": {"contrasts": {"task": {"task": 1}}},
        },
        {"name": "group", "reads": {"effects": ["maps", "model.task_effect"]}},
    ],
}


def _plan(change=lambda c: None):
    config = copy.deepcopy(GOOD)
    change(config)
    return plan_analysis(AnalysisConfig.model_validate(config))


def test_kinds_and_lifetimes_follow_the_chain() -> None:
    plan = _plan()
    smooth, model, group = plan.steps
    assert smooth.writes == {"image": "series"}  # a series in, a series out
    assert model.writes["task_t"] == "volume" and model.writes["design"] == "table"
    assert "smooth.image" in model.frees and "smooth.image" not in smooth.frees
    assert "model.task_effect" in group.frees and "model.task_t" in model.frees
    assert plan.sources["smooth.image"] == "bold" and plan.sources["model.task_t"] == "model.task_t"


def _step(i: int, **changes):
    return lambda c: c["steps"][i].update(changes)


@pytest.mark.parametrize(
    "change,says",
    [
        (_step(0, name="smoth"), r"unknown analysis step 'smoth'; known: .*'smooth'"),
        (_step(0, options={"fwhm": 6}), r"fwhm: Extra inputs.*takes \['fwhm_mm'\]"),
        (_step(0, options={"fwhm_mm": -1}), "fwhm_mm: .*greater than 0"),
        (_step(0, options={}), "fwhm_mm: Field required"),
        (_step(0, reads={}), r"also needs \['image'\]"),
        (_step(0, reads={"image": "bald"}), r"'bald', which no input or earlier step gives"),
        (_step(0, reads={"image": "model.task_t"}), "no input or earlier step"),
        (_step(0, reads={"image": "events"}), "takes volume or series, but 'events' is a table"),
        (_step(0, reads={"image": "bold", "msk": "bold"}), r"no port \['msk'\]; .*'mask'"),
        (_step(0, reads={"image": ["bold", "bold"]}), "takes one value, got 2"),
        (_step(0, reads={"image": "maps"}), "takes one value, 'maps' lists paths"),
        (_step(2, reads={"effects": []}), "at least one value"),
        (_step(1, options={}), "name at least one contrast"),
        (
            _step(1, options={"contrasts": {"a": {"b": 1}}, "f_contrasts": {"a": [{"b": 1}]}}),
            r"share the names \['a'\]",
        ),
        (lambda c: c["steps"].pop(1), "model.task_effect"),
        (lambda c: c["inputs"]["bold"].update(kind="film"), "unknown kind 'film'"),
        (lambda c: c["inputs"]["bold"].update(kind="pulse"), "written, never read"),
        (lambda c: c["inputs"]["bold"].update(kind="gradients"), r"also needs \['bvec'\]"),
        (lambda c: c["inputs"]["events"].update(tr_s=2), r"a table takes no \['tr_s'\]"),
        (
            lambda c: c["inputs"].update(more={"kind": "json", "path": "a.json"}),
            r"no step reads the inputs \['more'\]",
        ),
    ],
)
def test_refusals(change, says) -> None:
    with pytest.raises(AnalysisConfigError, match=says):
        _plan(change)


def test_a_library_without_a_function_is_reported_by_step(monkeypatch) -> None:
    from spectramr_io import fmri

    monkeypatch.delattr(fmri, "smooth")
    with pytest.raises(AnalysisConfigError, match=r"step 'smooth': .*smooth"):
        _plan()


@pytest.mark.parametrize(
    "text,says",
    [
        ("analysis: {output: o, steps: []}", "analysis.steps: "),
        ("analysis: {output: o, stepps: []}", "analysis.stepps: Extra inputs"),
        ("model: {}", "analysis: Field required"),
        ("analysis: {output: o, output: p}", "output"),
    ],
)
def test_a_wrong_file_names_the_key(tmp_path, text, says) -> None:
    path = tmp_path / "a.yaml"
    path.write_text(text)
    with pytest.raises(AnalysisConfigError, match=says):
        load_plan(path)
    with pytest.raises(AnalysisConfigError, match=r"none\.yaml"):
        load_plan(tmp_path / "none.yaml")

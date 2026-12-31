"""The options of a step end where the library's do: outside is refused by the plan, on the edge runs."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from spectramr.data.analysis import Gradients, Image, get_kind
from spectramr.infrastructure.analysis import ANALYSIS_STEPS, get_analysis
from spectramr.infrastructure.analysis.plan import AnalysisConfigError, load_plan

RF = {"kind": "excitation", "samples": 64, "duration_ms": 2, "tbw": 4}
WALL = {"blood": 1, "myocardium": 2, "right_blood": 3, "base": "first"}
#: The options a step cannot do without.
NEEDED = {
    "smooth": {"fwhm_mm": 4}, "first_level": {"contrasts": {"a": {"a": 1}}},
    "track_fod": {"seed": 0}, "highpass": {"cutoff": 0.1}, "invert": {"frequency": 50},
    "unring": {"axes": [0, 1]}, "estimate_susceptibility": {"axis": 1}, "unwarp": {"axis": 1},
    "ventricle_function": {"blood": 1}, "wall_thickness": WALL,
    "vessel_flow_measures": {"period_ms": 800}, "rf_design": RF,
}  # fmt: skip
LEVEL = {"blur_mm": 1, "points": 100, "iterations": 5, "step": 1}

OUTSIDE = [
    ("slice_timing", {"slice_times_s": [-0.1, 0], "slice_axis": 2}),
    ("slice_timing", {"slice_times_s": [], "slice_axis": 2}),
    ("slice_timing", {"slice_times_s": [0, 1]}),
    ("slice_timing", {"reference_s": -0.1}),
    ("motion_correct", {"reference": -1}),
    ("motion_correct", {"radius_mm": 0}),
    ("motion_correct", {"levels": []}),
    *(("motion_correct", {"levels": [LEVEL | bad]}) for bad in (
        {"blur_mm": -0.1}, {"points": 0}, {"iterations": 0}, {"step": 0})),
    ("smooth", {"fwhm_mm": 0}),
    ("smooth", {"fwhm_mm": float("inf")}),
    ("first_level", {"high_pass_s": 0}),
    ("first_level", {"reference_s": -1}),
    ("first_level", {"contrasts": {"a": {"a": 0}}}),
    ("first_level", {"contrasts": {"a": {"a": float("nan")}}}),
    ("first_level", {"contrasts": {"a.b": {"a": 1}}}),
    ("first_level", {"f_contrasts": {"f": []}}),
    ("first_level", {"f_contrasts": {"f": [{"a": 1}, {"a": 2}]}}),
    ("first_level", {"hrf": {"undershoot_ratio": 1}}),
    ("first_level", {"hrf": {"length_s": 0}}),
    ("group", {"level": 0}),
    ("group", {"level": 1}),
    ("sign_flip", {"cluster_t": 0}),
    ("sign_flip", {"permutations": 0}),
    ("sign_flip", {"seed": -1}),
    ("correct_diffusion", {"reference": -1}),
    ("kurtosis", {"reweight": -1}),
    ("kurtosis", {"floor": -1e-9}),
    ("response", {"lmax": 7}),
    ("response", {"voxel_count": 0}),
    ("csd", {"lmax": 5}),
    ("csd", {"penalty": 0}),
    ("csd", {"threshold": 1}),
    ("csd", {"iterations": 0}),
    ("peaks", {"count": 0}),
    ("peaks", {"relative": 1}),
    ("peaks", {"relative": -0.01}),
    ("peaks", {"separation": -0.1}),
    ("peaks", {"separation": 90}),
    ("track", {"step": 0}),
    ("track", {"max_angle": 0}),
    ("track", {"max_angle": 90}),
    ("track", {"min_length": -1}),
    ("track", {"min_length": 11, "max_length": 10}),
    ("track", {"step": 2, "max_length": 1}),
    ("track_fod", {"per_voxel": 0}),
    ("track_fod", {"step": 2, "max_length": 1}),
    ("highpass", {"cutoff": 0}),
    ("highpass", {"order": 0}),
    ("invert", {"average": 4}),
    ("invert", {"average": 0}),
    ("invert", {"smooth": -0.1}),
    ("invert", {"frequency": 0}),
    ("invert", {"density": 0}),
    ("n4", {"shrink": 0}),
    ("n4", {"mesh": [1, 0, 1]}),
    ("n4", {"iterations": []}),
    ("n4", {"iterations": [50, -1]}),
    ("n4", {"tolerance": -1e-9}),
    ("n4", {"fwhm": 0}),
    ("n4", {"noise": 0}),
    ("n4", {"bins": 7}),
    ("unring", {"axes": [1, 1]}),
    ("unring", {"axes": [0, 3]}),
    ("unring", {"shifts": 0}),
    ("unring", {"window": [0, 3]}),
    ("unring", {"window": [3, 2]}),
    ("deface", {"margin_mm": -1}),
    ("deface", {"angle_deg": -1}),
    ("deface", {"angle_deg": 90}),
    ("estimate_susceptibility", {"levels": []}),
    ("estimate_susceptibility", {"levels": [[-0.1, 2, 5]]}),
    ("estimate_susceptibility", {"levels": [[1, 0.9, 5]]}),
    ("estimate_susceptibility", {"levels": [[1, 2, -1]]}),
    ("estimate_susceptibility", {"smooth": -0.1}),
    ("unwarp", {"polarity": 0}),
    ("brain_mask", {"threshold": 0}),
    ("brain_mask", {"threshold": 1}),
    ("brain_mask", {"smoothness": 0}),
    ("brain_mask", {"iterations": 0}),
    ("brain_mask", {"height_mm": 0}),
    ("to_template", {"iterations": []}),
    ("to_template", {"iterations": [10, -1]}),
    ("to_template", {"smoothing_mm": 0}),
    ("to_template", {"radius": 0}),
    ("resample", {"default": float("nan")}),
    ("fuse_labels", {"radius": 0}),
    ("organ_measures", {"ids": []}),
    ("ventricle_function", {"heart_rate_bpm": 0}),
    ("vessel_flow_measures", {"period_ms": 0}),
    ("sequence_safety", {"dt_s": 0}),
    ("sequence_safety", {"iec": {"reach_m": 0}}),
    ("sequence_safety", {"rf_period_s": 0}),
    *(("rf_design", bad) for bad in (
        {"samples": 15}, {"samples": 1025}, {"duration_ms": 0}, {"tbw": 0.99}, {"d1": 0},
        {"d1": 0.2}, {"d2": 0.2}, {"kind": "small_tip"}, {"kind": "small_tip", "flip_deg": 31},
        {"flip_deg": 20}, {"multiband": {"offsets_hz": [0]}})),
]  # fmt: skip


def _plan(folder: Path, name: str, options: dict, *optional: str):
    """The plan of one step with an input of the right kind at every port it needs."""
    entry, inputs = get_analysis(name), {}
    for port in entry.ports.values():
        if port.optional and port.name not in optional:
            continue
        kind = get_kind(port.kinds[0])
        inputs[port.name] = {"kind": kind.name, "path": f"{port.name}{kind.suffixes[0]}"}
        inputs[port.name] |= {"bvec": "a.bvec"} if kind.required else {}
    step = {"name": name, "id": "it", "reads": {p: p for p in inputs}}
    step["options"] = NEEDED.get(name, {}) | options
    path = folder / "a.yaml"
    path.write_text(
        yaml.safe_dump({"analysis": {"output": "o", "inputs": inputs, "steps": [step]}})
    )
    return load_plan(path)


@pytest.mark.parametrize("name", sorted(ANALYSIS_STEPS))
def test_every_step_plans_with_the_least_it_needs(tmp_path, name) -> None:
    assert _plan(tmp_path, name, {}).steps[0].key == "it"


@pytest.mark.parametrize("name,options", OUTSIDE, ids=lambda v: str(v)[:60])
def test_just_outside_a_limit_is_refused_by_the_plan(tmp_path, name, options) -> None:
    with pytest.raises(AnalysisConfigError, match=f"options of '{name}'|slice times need"):
        _plan(tmp_path, name, options)


@pytest.mark.parametrize(
    "name,options,ports,says",
    [
        ("to_template", {}, ["scan_mask"], "needs template_mask"),
        ("resample", {"interpolation": "bspline"}, ["displacement"], "bspline does not take"),
        ("fuse_labels", {}, ["images"], "both images and target"),
        ("fuse_labels", {}, ["target"], "both images and target"),
        ("slice_timing", {"slice_times_s": [0], "slice_axis": 2}, ["sidecar"], "not both"),
    ],
)
def test_ports_and_options_that_do_not_go_together(tmp_path, name, options, ports, says) -> None:
    with pytest.raises(AnalysisConfigError, match=says):
        _plan(tmp_path, name, options, *ports)


def _image(shape: tuple, **changes) -> Image:
    values = torch.from_numpy(1 + np.random.default_rng(0).random(shape)).float()
    return Image(values, np.diag([2.0, 2.0, 2.0, 1.0]), **changes)


def _wave() -> Image:
    x = torch.arange(24.0)[:, None, None].expand(24, 24, 24)
    return Image(torch.exp(0.8j * x), np.diag([2.0, 2.0, 2.0, 1.0]))


VOLUME, HARMONICS = (12, 12, 12), (3, 3, 3, 15)


@pytest.mark.parametrize(
    "name,options,ports",
    [
        *(("n4", o, {"image": lambda: _image(VOLUME)}) for o in (
            {"bins": 8, "iterations": [1], "shrink": 1}, {"iterations": [0]}, {"tolerance": 0})),
        *(("unring", o, {"image": lambda: _image(VOLUME)}) for o in (
            {"window": [1, 1], "shifts": 1}, {"axes": [2, 0], "window": [3, 3]})),
        *(("estimate_susceptibility", {"levels": [level], "smooth": 0},
           {"up": lambda: _image(VOLUME), "down": lambda: _image(VOLUME)})
          for level in ([0, 1, 1], [1, 2, 0])),
        ("sign_flip", {"permutations": 1, "cluster_t": 1e-3},
         {"effects": lambda: [_image((3, 3, 3)), _image((3, 3, 3))]}),
        ("smooth", {"fwhm_mm": 1e-3}, {"image": lambda: _image(VOLUME)}),
        *(("peaks", o, {"fod": lambda: _image(HARMONICS)}) for o in (
            {"relative": 0, "separation": 0}, {"relative": 0.999, "separation": 89.9})),
        ("highpass", {"cutoff": 1e-3, "order": 1}, {"wave": _wave}),
        ("invert", {"average": 1, "smooth": 0}, {"wave": _wave}),
        ("track", {"step": 1, "min_length": 1, "max_length": 1, "max_angle": 89.9, "cutoff": 0},
         {"peaks": lambda: _image((4, 4, 4, 3)),
          "seeds": lambda: Image(torch.ones(4, 4, 4, dtype=torch.bool), np.eye(4))}),
        ("vessel_flow_measures", {"period_ms": 1e-3},
         {"velocity": lambda: _image((4, 4, 1, 3)),
          "lumen": lambda: Image(torch.ones(4, 4, 1, dtype=torch.bool), np.eye(4))}),
        *(("rf_design", o, {}) for o in (
            {"samples": 16, "tbw": 1, "d1": 0.199, "d2": 0.199}, {"samples": 1024, "tbw": 16},
            {"kind": "small_tip", "flip_deg": 30})),
    ],
    # The ports hold functions, whose text differs between test processes.
    ids=lambda v: str(v)[:60] if isinstance(v, str) or not any(map(callable, v.values())) else "+".join(v),
)  # fmt: skip
def test_the_library_takes_the_edge_of_a_limit(tmp_path, name, options, ports) -> None:
    step = _plan(tmp_path, name, options).steps[0]
    assert set(step.entry.run(step.options, **{k: make() for k, make in ports.items()})) == set(
        step.writes
    )


def test_what_the_files_already_tell() -> None:
    """Refused by ``check``, from headers and small files: the library would after the reading."""
    from spectramr.data.analysis import Table

    table = Gradients(np.full(5, 1000.0), np.zeros((5, 3)))
    series = _image((2, 2, 4, 6), tr_s=2.0)
    for name, options, given, says in (
        ("motion_correct", {"reference": 6}, {"series": series}, "there are 6 volumes"),
        ("slice_timing", {"slice_times_s": [0, 1], "slice_axis": 2}, {"series": series}, "4 slices"),
        ("slice_timing", {"slice_times_s": [0, 1, 1, 2], "slice_axis": 2}, {"series": series},
         "outside the repetition time"),
        ("kurtosis", {}, {"series": series, "gradients": table}, "5 b-values .* for 6 volumes"),
        ("correct_diffusion", {}, {"gradients": table}, "no volume has b <= 50"),
        ("correct_diffusion", {"reference": 5}, {"gradients": table}, "there are 5 volumes"),
        ("csd", {"lmax": 6}, {"response": torch.ones(5)}, "needs a response of 4"),
        ("seed_correlation", {}, {"series": series, "confounds": Table({"a": (1.0,) * 5})},
         "5 confound rows for 6 volumes"),
        ("curl", {}, {"wave": series}, "three components"),
        ("wave_harmonic", {}, {"phase": _image((4, 4, 4, 2))}, "3 or more offsets"),
        ("vessel_flow_measures", {}, {"velocity": series}, "one slice"),
        ("rf_design", {"samples": 16, "tbw": 60}, {}, "transition width"),
    ):  # fmt: skip
        entry = get_analysis(name)
        with pytest.raises(ValueError, match=says):
            entry.check(entry.options(**(NEEDED.get(name, {}) | options)), given, {})  # ty: ignore[not-callable]
    for name, count in (("sign_flip", 1), ("group", 1)):
        entry = get_analysis(name)
        with pytest.raises(ValueError, match="two or more subjects"):
            entry.check(entry.options(), {}, {"effects": count})  # ty: ignore[not-callable]

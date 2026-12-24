"""Fitness function: normalization is decided by ``NormalizationPlan`` alone (rule 17).

``data/chain/normalization_plan.py`` decides how an arm normalizes, and
``data/normalization/`` with the plane's normalization stages implements the normalizers it
chooses. Anywhere else, a
read of a ``data.processing`` normalization knob or a call that normalizes, builds a
normalization transform or spec, or resolves one is a second decider. The sites that predate
the plan are baselined per file with a count that may only fall; a stale or loose baseline
line fails, so the baseline is lowered in the change that removes a site.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from ._fitness_lib import (
    _parse,
    baseline_identity,
    baseline_measurement,
    grown_measurements,
    iter_src_files,
    load_baseline,
    ratchet,
    rel,
    stale_entries,
)

pytestmark = pytest.mark.architecture

BASELINE = "normalization_deciders.txt"
HEADER = "Normalization decided outside NormalizationPlan (rule 17); counts may only fall"
OWNERS = frozenset(
    {
        "src/spectramr/data/chain/normalization_plan.py",
        *(
            f"src/spectramr/data/normalization/{m}.py"
            for m in ("image_math", "image_spec", "kspace_knobs", "kspace_spec")
        ),
    }
)
#: The ``data.processing`` knobs that decide normalization.
KNOBS = frozenset(
    {
        "enable_kspace_normalization",
        "kspace_percentile",
        "enable_log_scaling",
        "log_scaling_center_fraction",
        "kspace_scale_domain",
        "kspace_scale_reference",
        "normalization_type",
        "normalization_kwargs",
        "enable_image_normalization",
        "enable_image_rescale",
    }
)
#: Calls that normalize, build a normalization transform or spec, or resolve one.
DECIDING_CALLS = frozenset(
    {
        "normalize_tensor",
        "normalize_percentile",
        "normalize_zscore",
        "normalize_minmax",
        "normalize_kspace_robust",
        "KSpaceNormalizationTransform",
        "ImageNormalizationTransform",
        "KSpaceNormalizationSpec",
        "ImageNormalizationSpec",
        "from_data_config",
        "from_declared",
        "resolve_image_normalization",
        "resolve_normalization",
    }
)


def _called_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _string_arg(node: ast.Call, index: int) -> str | None:
    if len(node.args) > index:
        arg = node.args[index]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _is_knob_read(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        return node.attr in KNOBS
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        key = node.slice
        return isinstance(key, ast.Constant) and key.value in KNOBS
    if isinstance(node, ast.Call):
        name = _called_name(node)
        if name == "getattr":
            return _string_arg(node, 1) in KNOBS
        if name == "get" and isinstance(node.func, ast.Attribute):
            return _string_arg(node, 0) in KNOBS
    return False


def _is_deciding_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _called_name(node) in DECIDING_CALLS


def count_deciding_sites(tree: ast.Module) -> int:
    """Knob reads plus deciding calls in ``tree``."""
    return sum(1 for node in ast.walk(tree) if _is_knob_read(node) or _is_deciding_call(node))


def scan_deciders(
    paths: Iterable[Path] | None = None, name_of: Callable[[Path], str] = rel
) -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files() if paths is None else paths:
        if name_of(path) in OWNERS:
            continue
        tree = _parse(path)
        if tree is None:
            raise AssertionError(
                f"{name_of(path)} does not parse; the normalization gate cannot read it"
            )
        n = count_deciding_sites(tree)
        if n:
            offenders.add(f"{name_of(path)} ({n} sites)")
    return offenders


def test_no_new_normalization_decider() -> None:
    current = scan_deciders()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Read the arm's NormalizationPlan (TransformChainConfig.normalization or "
        "NormalizationPlan.from_config) instead of re-deciding normalization (rule 17).\n"
        f"new: {sorted(new)}\ngrown: {grown}"
    )


def test_baseline_has_no_stale_entries() -> None:
    stale = stale_entries(BASELINE, scan_deciders())
    assert not stale, (
        f"These files no longer decide normalization; delete their lines: {sorted(stale)}"
    )


def test_baseline_counts_are_tight() -> None:
    recorded = {baseline_identity(e): baseline_measurement(e) for e in load_baseline(BASELINE)}
    loose = {
        baseline_identity(e): (recorded[baseline_identity(e)], baseline_measurement(e))
        for e in scan_deciders()
        if baseline_identity(e) in recorded
        and baseline_measurement(e) < recorded[baseline_identity(e)]
    }
    assert not loose, f"Lower these recorded counts so the headroom cannot be refilled: {loose}"


def test_the_owners_exist_and_would_otherwise_offend() -> None:
    root = Path(__file__).resolve().parents[2]
    for name in OWNERS:
        tree = _parse(root / name)
        assert tree is not None and count_deciding_sites(tree) > 0, f"{name} needs no exemption"


# One plant per shape the gate claims; each must count exactly once. The last ones must not.
_RED = {
    "attribute_read": "flag = config.data.processing.enable_kspace_normalization",
    "dict_get": 'kind = processing.get("normalization_type")',
    "getattr_string": 'pct = getattr(processing, "kspace_percentile", 0.99)',
    "subscript": 'domain = processing["kspace_scale_domain"]',
    "branch_on_knob": "if cfg.processing.enable_log_scaling:\n    pass",
    "normalizer_in_a_dataset": "out = normalize_tensor(x, cfg)",
    "module_normalizer": "out, _ = norm.normalize_minmax(x)",
    "transform_outside_the_chain": "t = KSpaceNormalizationTransform(percentile=0.99)",
    "spec_resolved_elsewhere": "spec = KSpaceNormalizationSpec.from_data_config(data)",
    "image_resolver_elsewhere": "spec = resolve_image_normalization(normalization_type=t)",
}
_GREEN = {
    "knob_assigned": "processing.normalization_type = 'none'",
    "other_attribute": "x = cfg.processing.rescale_percentiles",
    "plan_read": "spec = config.normalization.kspace",
    "unrelated_get": 'v = d.get("percentile")',
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_each_planted_shape_is_counted_once(shape) -> None:
    assert count_deciding_sites(ast.parse(_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_what_is_not_a_decision_is_not_counted(shape) -> None:
    assert count_deciding_sites(ast.parse(_GREEN[shape])) == 0


def test_a_planted_decider_in_a_dataset_turns_the_gate_red(tmp_path) -> None:
    planted = tmp_path / "src" / "spectramr" / "data" / "datasets" / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(
        "def load(x, cfg):\n"
        "    if cfg.processing.normalization_type != 'none':\n"
        "        x = normalize_tensor(x, cfg)\n"
        "    return x\n"
    )
    found = scan_deciders([planted], name_of=lambda p: str(p.relative_to(tmp_path)))
    assert found == {"src/spectramr/data/datasets/planted.py (2 sites)"}
    baselined = {baseline_identity(e) for e in load_baseline(BASELINE)}
    assert not {baseline_identity(e) for e in found} & baselined

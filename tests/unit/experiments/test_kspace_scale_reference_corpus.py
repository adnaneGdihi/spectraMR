"""Which ``experiments/inprogress`` arms measure the k-space scale on the input.

``data.processing.kspace_scale_reference`` defaults to ``"target"``, the order
every arm trained under before the knob existed, so an arm that does not
declare it is unchanged. The n2n and ``self_supervised`` cohorts and every
M4Raw ``kspace_filling`` arm that normalizes k-space declare ``"input"``,
because prediction measures the scale on the input (deployment has no target;
#2754, #2768). The fastMRI ports
drop it: their target is the acquisition itself. These tests read YAML and
resolve the schema; none builds a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from tests.utils.corpus import tracked_yamls

_INPROGRESS = Path(__file__).resolve().parents[3] / "experiments" / "inprogress"
_N2N_DIRS = (_INPROGRESS / "n2n", _INPROGRESS / "n2n_repetition")
_N2N_ARMS = sorted(p for d in _N2N_DIRS for p in tracked_yamls(d, "n2n_*.yaml", recursive=False))
_KSPACE_FILLING = _INPROGRESS / "kspace_filling"
#: Cohorts whose every arm takes its scale from the measured input.
_WHOLE_COHORTS = (_INPROGRESS / "self_supervised", _INPROGRESS / "change_sensitivity")
#: The SSDU arms kept in other cohorts and the ambient arm compared with one of them:
#: no reference may enter their scale either.
_SSDU_ELSEWHERE = {
    _INPROGRESS / "diffusion" / "ambient_adps_m4raw_r8.yaml",
    _INPROGRESS / "diffusion" / "ssdu_m4raw_r8_ambient_control.yaml",
    _INPROGRESS / "reconstruction" / "ssdu_selfsup_m4raw.yaml",
}
#: Classical solver arms: their scale comes from the measured input.
_SOLVER_ARMS = {
    _INPROGRESS / "reconstruction" / f"{name}.yaml"
    for name in (
        "cg_sense_m4raw_r2", "grappa_m4raw_r2", "grappa_m4raw_r2_sense", "homodyne_m4raw_pf75",
        "l1_spirit_m4raw_poisson_r4", "l1_wavelet_m4raw_poisson_r4", "nlinv_m4raw_r2",
        "pocs_pf_m4raw_pf75", "pruno_m4raw_r2", "solver_seats_cg_sense_front_m4raw_r2",
        "solver_seats_cg_sense_slot_learned_m4raw_r2", "solver_seats_cg_sense_slot_m4raw_r2",
        "solver_seats_grappa_fill_m4raw_r2", "solver_seats_network_m4raw_r2",
        "solver_seats_nlinv_maps_m4raw_r2", "spirit_pocs_m4raw_r2", "zero_filled_m4raw_pf75",
        "zero_filled_m4raw_poisson_r4", "zero_filled_m4raw_r2",
    )
}  # fmt: skip
#: Mixed runs and their controls: real and simulated scans share the scale of the measured input.
_TWIN_ARMS = {
    _INPROGRESS / "scanner_twin" / f"scanner_twin_{name}.yaml"
    for name in (
        "curve_m4raw", "curve_real0", "curve_real25", "curve_real100",
        "mixed_m4raw_one_scale",
    )
}  # fmt: skip
#: An arm outside both cohorts, loaded end to end to show the default reaches it.
_CONTROL = (
    _INPROGRESS / "kspace_filling_fastmri_brain" / "fastmri_brain_experiment_11_kfn_none.yaml"
)


def _declared_reference(cfg: Any) -> Any:
    if not isinstance(cfg, dict):
        return None
    processing = (cfg.get("data") or {}).get("processing") or {}
    return processing.get("kspace_scale_reference") if isinstance(processing, dict) else None


def _declarers(arms: dict[Path, Any]) -> set[Path]:
    """The arms that declare the knob at all."""
    return {path for path, cfg in arms.items() if _declared_reference(cfg) is not None}


def _normalizes_kspace(cfg: Any) -> bool:
    processing = (cfg.get("data") or {}).get("processing") or {} if isinstance(cfg, dict) else {}
    return bool(isinstance(processing, dict) and processing.get("enable_kspace_normalization"))


def _expected_declarers(arms: dict[Path, Any]) -> set[Path]:
    """The n2n, whole-cohort, SSDU, solver, simulator and normalizing kspace_filling arms."""
    filling = {
        path
        for path, cfg in arms.items()
        if _KSPACE_FILLING in path.parents and _normalizes_kspace(cfg)
    }
    whole = {path for path in arms if any(d in path.parents for d in _WHOLE_COHORTS)}
    named = (_SSDU_ELSEWHERE | _SOLVER_ARMS | _TWIN_ARMS) & arms.keys()
    return set(_N2N_ARMS) | whole | filling | named


def _corpus() -> dict[Path, Any]:
    out: dict[Path, Any] = {}
    for path in tracked_yamls(_INPROGRESS):
        try:
            out[path] = yaml.safe_load(path.read_text())
        except yaml.YAMLError:
            continue  # not this test's concern; the load gate owns unparsable files
    return out


def test_the_schema_default_is_the_historical_target_order() -> None:
    assert DataConfigSchema().processing.kspace_scale_reference == "target"


@pytest.mark.skipif(not _INPROGRESS.is_dir(), reason="corpus not present")
def test_exactly_the_input_scaled_cohorts_declare_the_reference() -> None:
    """Exactly the arms of :func:`_expected_declarers` declare it."""
    corpus = _corpus()
    declarers, expected = _declarers(corpus), _expected_declarers(corpus)
    assert declarers == expected, sorted(str(p) for p in declarers ^ expected)
    assert all(_declared_reference(corpus[p]) == "input" for p in declarers)


def test_a_normalizing_kspace_filling_arm_without_the_reference_is_caught() -> None:
    """PLANTED: a kspace_filling arm that normalizes but omits the knob."""
    arm = _KSPACE_FILLING / "planted.yaml"
    planted = {arm: {"data": {"processing": {"enable_kspace_normalization": True}}}}
    assert (_expected_declarers(planted) - set(_N2N_ARMS)) - _declarers(planted) == {arm}


def test_the_declarer_predicate_sees_a_planted_arm() -> None:
    """PLANTED: an arm outside the cohort that declares the knob is caught."""
    planted = {
        Path("elsewhere/x.yaml"): {
            "data": {"processing": {"kspace_scale_reference": "input"}}
        },
        Path("other/y.yaml"): {"data": {"processing": {"kspace_scale_domain": "image"}}},
        Path("other/z.yaml"): None,
    }
    assert _declarers(planted) == {Path("elsewhere/x.yaml")}


@pytest.mark.skipif(not _CONTROL.is_file(), reason="control arm not present")
def test_an_undeclaring_arm_resolves_to_target() -> None:
    config = TrainingSettings.from_yaml(_CONTROL)
    assert config.data.processing.kspace_scale_reference == "target"
    assert KSpaceNormalizationSpec.from_data_config(config.data).scale_reference == "target"


@pytest.mark.skipif(not _N2N_ARMS, reason="n2n cohort not present")
def test_the_n2n_cohorts_have_eighteen_and_two_arms() -> None:
    """n2n/: arms A-H with their alpha, attention, barrier-weight and theta variants.
    n2n_repetition/: the third-repetition arms K and P (ff4fe3cf74)."""
    counts = {d.name: sum(p.parent == d for p in _N2N_ARMS) for d in _N2N_DIRS}
    assert counts == {"n2n": 18, "n2n_repetition": 2}, [p.stem for p in _N2N_ARMS]


@pytest.mark.parametrize("arm", _N2N_ARMS, ids=lambda p: p.stem)
def test_every_n2n_arm_loads_and_resolves_input(arm: Path) -> None:
    config = TrainingSettings.from_yaml(arm)
    assert config.data.processing.kspace_scale_reference == "input"
    assert KSpaceNormalizationSpec.from_data_config(config.data).scale_reference == "input"


class _ConfigProxy:
    """The shape ``DataPipelineDirector`` hands ``from_training_config``.

    The production proxy is local to the director's method, so this repeats
    its two lines: ``undersampling`` set explicitly, everything else delegated.
    """

    def __init__(self, data: Any, undersampling: Any) -> None:
        self._data = data
        self.undersampling = undersampling

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)


def _built_references(config: TrainingSettings) -> dict[str, list[str]]:
    from spectramr.data.chain.chain_config_reader import chain_config_from_training_config
    from spectramr.data.chain.chain_plan import build_transform_chain
    from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform

    tcfg = chain_config_from_training_config(
        _ConfigProxy(config.data, config.undersampling)
    )
    chains = {
        "train": build_transform_chain(tcfg, "train"),
        "val": build_transform_chain(tcfg, "val"),
    }
    return {
        split: [
            t.spec.scale_reference
            for t in chain.transforms
            if isinstance(t, KSpaceNormalizationTransform)
        ]
        for split, chain in chains.items()
    }


@pytest.mark.parametrize("arm", _N2N_ARMS, ids=lambda p: p.stem)
def test_the_built_n2n_chains_measure_on_the_input(arm: Path) -> None:
    """The transform that runs, not just the resolved config, carries "input"."""
    assert _built_references(TrainingSettings.from_yaml(arm)) == {
        "train": ["input"],
        "val": ["input"],
    }


@pytest.mark.skipif(not _N2N_ARMS, reason="n2n cohort not present")
def test_the_built_chain_follows_an_undeclared_reference(tmp_path: Path) -> None:
    """PLANTED: the same arm without the key builds a target-first chain."""
    raw = yaml.safe_load(_N2N_ARMS[0].read_text())
    del raw["data"]["processing"]["kspace_scale_reference"]
    planted = tmp_path / _N2N_ARMS[0].name
    planted.write_text(yaml.safe_dump(raw))
    config = TrainingSettings.from_yaml(planted)
    assert _built_references(config) == {"train": ["target"], "val": ["target"]}

"""The coil-agnostic arms differ from C0 only in the declared Phase 4 bundle.

``experiments/inprogress/kspace_filling/coil_agnostic/`` holds the Phase 4 arm of the M4Raw
k-space program (SPEC_PHASE4_COIL_AGNOSTIC.md section 6) and its seed replicates. Against
``relaunch_c0/experiment_11_c0.yaml`` it changes a bundle (backbone, image-domain bridge, coil
whitening, coil dropout), not one factor, so its comparison with C0 is attributable only if nothing
outside that bundle drifts. This test resolves every arm through ``TrainingSettings`` (no model is
built), diffs it against the resolved C0 and requires the differing keys to equal the bundle plus
the seed of a replicate.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.audit.test_kspace_relaunch_c0_cohort_diff import _resolved, differing_keys
from tests.utils.corpus import tracked_yamls

_KSPACE = Path(__file__).resolve().parents[2] / "experiments" / "inprogress" / "kspace_filling"
_C0 = _KSPACE / "relaunch_c0" / "experiment_11_c0.yaml"
_COHORT = _KSPACE / "coil_agnostic"
_ARM = "experiment_11_c0_coil_agnostic"
_SEED = re.compile(r"_seed(\d+)$")

#: The Phase 4 bundle as resolved config paths. Removed keys resolve to ``None`` and are listed:
#: the seat refuses kspace_feature_norm (fixed coil count), and
#: network_log_compress requires force_pure_kspace: true.
BUNDLE: frozenset[str] = frozenset(
    {
        "model.model_kwargs.backbone.type",
        "model.model_kwargs.force_pure_kspace",
        "model.model_kwargs.condition_with_smaps",
        "model.model_kwargs.kspace_geometry_planes",
        "model.model_kwargs.kspace_feature_norm",
        "model.model_kwargs.network_log_compress",
        "data.coils.whitening.enabled",
        "data.coils.dropout.probability",
        "physics.data_consistency.noise_sigma_source",
    }
)

_ARMS = tracked_yamls(_COHORT)


@pytest.fixture(scope="module")
def control() -> dict[str, object]:
    return _resolved(_C0)


def test_the_cohort_holds_the_arm_and_its_seeds() -> None:
    assert sorted(p.stem for p in _ARMS) == [_ARM, f"{_ARM}_seed43", f"{_ARM}_seed44"]


@pytest.mark.parametrize("arm", _ARMS, ids=[p.stem for p in _ARMS])
def test_arm_differs_from_c0_only_in_the_bundle(arm: Path, control: dict[str, object]) -> None:
    resolved = _resolved(arm)
    seed = _SEED.search(arm.stem)
    assert differing_keys(control, resolved) == BUNDLE | ({"run.seed"} if seed else frozenset())
    assert resolved["run.seed"] == (int(seed.group(1)) if seed else 42)


@pytest.mark.parametrize("arm", _ARMS, ids=[p.stem for p in _ARMS])
def test_bundle_values(arm: Path) -> None:
    resolved = _resolved(arm)
    assert resolved["model.model_kwargs.backbone.type"] == "sense_combined_unet"
    assert resolved["data.coils.whitening.source"] == "committed"
    assert resolved["data.coils.dropout.min_coils"] == 2
    assert resolved["data.coils.eval_keep"] is None
    assert resolved["physics.data_consistency.noise_sigma_source"] == "whitened"


def test_a_planted_extra_key_is_caught(control: dict[str, object]) -> None:
    arm = _resolved(_COHORT / f"{_ARM}.yaml")
    planted = dict(arm, **{"physics.coil_processing.estimation.acs_size": 7})
    assert differing_keys(control, planted) == BUNDLE | {
        "physics.coil_processing.estimation.acs_size"
    }
    assert differing_keys(control, planted) != BUNDLE

"""Regression guard: every vf/_v2.yaml must carry the v2 standard.

The v2 standard (established by the cold-diffusion locus ablation and
applied across the vf/ campaign) requires three deployment-matched
validation fields:

* ``validation.sampler_steps`` — equal to the deployment sampler steps.
  Without this, the validation curve at 10 steps optimistically
  overstates deployment-time performance at 50 steps.
* ``validation.held_out_severity_eval`` — Boolean opt-in for the
  digital-twin-tagged severity-grid evaluation. Catches the
  cold-diffusion paradigm pitfall where models overfit to the in-
  distribution severity curriculum.
* ``validation.hallucination_test.enabled`` — feature-insertion sweep
  for clinical defensibility, on exactly the arms whose strategy computes it.

Plus every v2 YAML must validate cleanly through ``TrainingSettings``
(the load-bearing entrypoint that the orchestrator uses).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from spectramr.config.settings import TrainingSettings
from tests.utils.corpus import tracked_yamls

VF_DIR = Path(__file__).resolve().parents[3] / "experiments" / "inprogress" / "vf"


def _v2_yamls() -> list[Path]:
    return tracked_yamls(VF_DIR, "*_v2.yaml", recursive=False)


# Arms whose held-out operator is being built: empty since every vf/_v2 arm is served
# (plans/f5b-held-out-operators-2026-11-20.md, cohort PR 6). It may only stay empty.
_AWAITING_OPERATORS: frozenset[str] = frozenset()


@pytest.fixture(scope="module", params=_v2_yamls(), ids=lambda p: p.name)
def v2_yaml(request: pytest.FixtureRequest) -> Path:
    """One vf/_v2.yaml per parametrised invocation."""
    return request.param


@pytest.fixture(scope="module")
def v2_settings(v2_yaml: Path) -> TrainingSettings:
    """Parsed TrainingSettings for a v2 arm."""
    return TrainingSettings.from_yaml(v2_yaml)


class TestV2Loads:
    """Every v2 YAML must validate cleanly through TrainingSettings."""

    def test_loads(self, v2_settings: TrainingSettings) -> None:
        assert v2_settings is not None


class TestV2ValidationFields:
    """The three plan-mandated validation fields are declared where they run.

    All three moved in phase 10a and are read here at their CANONICAL paths,
    resolved through ``RENAMES`` rather than transcribed::

        validation.sampler_steps          -> validation.sampling.steps
        validation.held_out_severity_eval -> validation.gates.held_out_severity_eval
        validation.hallucination_test     -> validation.gates.hallucination_test

    The YAML side is unaffected: every record is still ``fold`` posture, so the
    arms keep declaring the legacy spelling and the validator relocates it.
    """

    def test_the_canonical_paths_are_the_ones_renames_declares(self) -> None:
        """Anti-transcription: if a record moves again, this fails first."""
        from spectramr.config.schemas.renames import RENAMES

        assert RENAMES["validation.sampler_steps"].canonical == (
            "validation.sampling.steps"
        )
        assert RENAMES["validation.held_out_severity_eval"].canonical == (
            "validation.gates.held_out_severity_eval"
        )
        assert RENAMES["validation.hallucination_test"].canonical == (
            "validation.gates.hallucination_test"
        )

    def test_sampler_steps_set(self, v2_settings: TrainingSettings) -> None:
        assert v2_settings.validation.sampling.steps is not None, (
            "validation.sampler_steps is required so the validation "
            "curve matches the deployment sampler step count."
        )
        assert v2_settings.validation.sampling.steps >= 1

    def test_held_out_evaluation_is_declared_where_it_can_run(
        self, v2_yaml: Path, v2_settings: TrainingSettings
    ) -> None:
        """A declared held-out evaluation must evaluate something; an arm without one
        must run a strategy that cannot serve held-out levels (declared = what runs)."""
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_class
        from spectramr.infrastructure.training.utils.held_out_severity import (
            declared_held_out_levels,
        )

        gates = v2_settings.validation.gates
        cls = declared_strategy_class(v2_settings)
        if gates.held_out_severity_eval:
            served = cls is not None and bool(declared_held_out_levels(cls, v2_settings))
            if v2_yaml.name in _AWAITING_OPERATORS:
                assert not served, f"{v2_yaml.name} is now served; remove it from the pending set"
                return
            assert served, "held_out_severity_eval is on but no held-out levels are declared"
            return
        probe = v2_settings.model_copy(
            update={
                "validation": v2_settings.validation.model_copy(
                    update={
                        "gates": gates.model_copy(
                            update={
                                "held_out_severity_eval": True,
                                "held_out_severity_grid": [1.25],
                            }
                        )
                    }
                )
            }
        )
        from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

        assert cls is not None and held_out_blocker(cls, probe) is not None, (
            f"{cls.__name__ if cls else '?'} can serve held-out levels; declare them"
        )

    def test_hallucination_test_is_enabled_exactly_where_it_is_computed(
        self, v2_settings: TrainingSettings
    ) -> None:
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_class

        cls: Any = declared_strategy_class(v2_settings)
        assert cls is not None
        blocker = cls.hallucination_test_blocker(v2_settings)
        enabled = v2_settings.validation.gates.hallucination_test.enabled
        assert enabled is (blocker is None), blocker or f"{cls.__name__} computes it; enable it"


def test_the_tto_arm_builds_the_network_of_the_checkpoint_it_freezes() -> None:
    """The warm start matches names and shapes, so a changed scan order would load silently."""
    from spectramr.infrastructure.checkpointing.layout import CheckpointLayout

    tto: Any = TrainingSettings.from_yaml(VF_DIR / "experiment_vf_tto_v2.yaml")
    parent: Any = TrainingSettings.from_yaml(VF_DIR / f"{tto.checkpoint.produced_by_arm}.yaml")

    best = CheckpointLayout.for_run(parent.training.output_dir).best_path(parent.checkpoint.format)
    assert Path(tto.model.checkpoint_path) == best
    assert tto.model.model_dump(exclude={"checkpoint_path"}) == parent.model.model_dump(
        exclude={"checkpoint_path"}
    )


class TestProofArmsAreDropped:
    """Proof arms (vf_11..vf_20) must NOT be present as YAMLs.

    The DROPPED_PROOF_ARMS.md note relocated them to
    tests/test_vf_physics_identities.py — each is a deterministic
    mathematical identity, not a learnable problem.
    """

    DROPPED_STEMS = tuple(
        f"exp_vf_{n:02d}" for n in range(11, 21)
    )

    @pytest.mark.parametrize("stem", DROPPED_STEMS)
    def test_proof_arm_not_present(self, stem: str) -> None:
        matches = list(VF_DIR.glob(f"{stem}_*.yaml")) + list(VF_DIR.glob(f"{stem}.yaml"))
        assert not matches, (
            f"Proof arm {stem} should NOT exist in vf/ — it was "
            f"relocated to tests/test_vf_physics_identities.py "
            f"(see vf/DROPPED_PROOF_ARMS.md). Found: {matches}"
        )
